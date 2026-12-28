"""Size, FLOPs, latency and memory of frozen ViTESI and released DeepSIF. Protocol in speed_benchmark.md."""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2]), str(HERE.parents[1])]

MODELS = ("ViTESI 6L", "ViTESI 3L", "Original DeepSIF")
THREADS, ROUNDS = 8, 3
# (warm-up, timed) passes
PASSES = {("cuda", 1): (30, 100), ("cuda", 16): (5, 30), ("cpu", 1): (5, 30), ("cpu", 16): (2, 8)}
CPU_LIMIT, GPU_LIMIT, WAIT_SECONDS = 20, 10, 60


def cpu_load(seconds=1.0):
    """Share of all CPU time in use, from the Windows system counters."""
    def read():
        idle, kernel, user = (wintypes.FILETIME() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, (idle, kernel, user)))
        return [t.dwHighDateTime << 32 | t.dwLowDateTime for t in (idle, kernel, user)]
    first = read()
    time.sleep(seconds)
    idle, kernel, user = (b - a for a, b in zip(first, read()))
    return 100 * (1 - idle / (kernel + user))


def gpu_state():
    fields = "utilization.gpu,memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw"
    line = subprocess.check_output(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], text=True)
    return dict(zip(fields.split(","), map(float, line.strip().split(","))))


def wait_until_quiet():
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        state = dict(cpu_percent=cpu_load(), **gpu_state())
        if state["cpu_percent"] < CPU_LIMIT and state["utilization.gpu"] < GPU_LIMIT:
            return state
        if time.monotonic() > deadline:
            raise SystemExit(f"Machine is busy, nothing measured: {state}")


class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ("peak_set", "working_set", "a", "b", "c", "d", "pagefile", "peak_pagefile")]


def working_set():
    counters = MemoryCounters(cb=ctypes.sizeof(MemoryCounters))
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError("Cannot read process memory")
    return counters.working_set


def growth_during(run):
    """Largest working-set growth while `run` executes, sampled about every millisecond."""
    start, done = working_set(), threading.Event()
    seen = [start]

    def watch():
        while not done.wait(0.001):
            seen.append(working_set())

    thread = threading.Thread(target=watch)
    thread.start()
    try:
        run()
    finally:
        done.set()
        thread.join()
    return max(*seen, working_set()) - start


def load(name, args):
    import gfp_audit
    if name == "Original DeepSIF":
        model = gfp_audit.load_deepsif(args.deepsif_root)
        return model, lambda x: model(x)["last"]
    model = gfp_audit.load_vit(int(name[-2]), args.data_root / "model_training/results")
    return model, model


def matrix_flops(name, times=500):
    """Matrix multiply-adds for one window from the layer shapes, times two."""
    if name == "Original DeepSIF":
        sensors, hidden, regions = 75, 500, 994
        spatial = 2 * sensors ** 2 + 2 * sensors * hidden + 2 * hidden ** 2
        lstm = sum(4 * (size + regions) * regions for size in (hidden, regions, regions))
        return 2 * times * (spatial + lstm)
    width, mlp, depth = 256, 512, int(name[-2])
    ends = 75 * width + width * 994
    layer = 4 * width ** 2 + 2 * width * mlp + 2 * times * width  # projections, feed-forward, two attention products
    return 2 * times * (ends + depth * layer)


def recorded_flops(name, args):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode
    model, forward = load(name, args)
    model.cpu()
    x = torch.zeros(1, 500, 75) if name == "Original DeepSIF" else torch.zeros(1, 75, 500)
    torch.backends.mha.set_fastpath_enabled(False)
    # Every fused kernel is off here, because the counter sees only plain matrix operations.
    with (torch.no_grad(), torch.backends.mkldnn.flags(enabled=False), sdpa_kernel(SDPBackend.MATH),
          FlopCounterMode(display=False) as counter):
        forward(x)
    return int(counter.get_total_flops())


def worker(args):
    import torch
    torch.set_num_threads(THREADS)
    torch.set_float32_matmul_precision("highest")
    data = np.load(args.out / "inputs.npz")
    model, forward = load(args.model, args)
    model.to(args.device)
    deepsif = args.model == "Original DeepSIF"
    inputs = torch.from_numpy(data["eeg"])
    if deepsif:
        inputs = inputs.transpose(1, 2).contiguous()
    inputs = inputs.to(args.device)
    gpu = args.device == "cuda"
    sync = torch.cuda.synchronize if gpu else (lambda: None)
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Expected FP32 weights")
    record = dict(model=args.model, device=args.device, round=args.round, parameters=sum(p.numel() for p in model.parameters()),
                  weight_bytes=weights, threads=torch.get_num_threads(), torch=torch.__version__, state=gpu_state(), runs=[])

    def measure(batch, label):
        x = inputs[:batch]
        warm, timed = PASSES[args.device, batch]
        if args.quick:
            warm, timed = 1, 2
        row = dict(batch=batch, mode=label)
        if gpu:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            forward(x)
            sync()
            row.update(peak_bytes=torch.cuda.max_memory_allocated(), working_bytes=torch.cuda.max_memory_allocated() - before)
        elif label == "default":
            row["working_bytes"] = growth_during(lambda: forward(x))
        for _ in range(warm):
            forward(x)
        sync()
        seconds = []
        for _ in range(timed):
            sync()
            start = time.perf_counter()
            forward(x)
            sync()
            seconds.append(time.perf_counter() - start)
        record["runs"].append(dict(row, milliseconds=[1000 * s for s in seconds]))

    with torch.inference_mode():
        # Smallest batch first, so CPU memory growth is not hidden by an earlier larger pass.
        for batch in (1, 16):
            measure(batch, "default")
        if not deepsif:
            torch.backends.mha.set_fastpath_enabled(False)
            for batch in (1, 16):
                measure(batch, "no fused attention")
            torch.backends.mha.set_fastpath_enabled(True)
        output = forward(inputs)
        output = output.transpose(1, 2) if deepsif else output
        found = np.array([float(output[i, :, t].abs().max()) for i, t in enumerate(data["peak"])])
    expected = data[args.model]
    record["largest_output_difference"] = float(np.max(np.abs(found / expected - 1)))
    if record["largest_output_difference"] > 1e-3:
        raise ValueError(f"Outputs differ from the evaluation path: {record['largest_output_difference']}")
    record["state_after"] = gpu_state()
    args.record.write_text(json.dumps(record), encoding="utf-8")


def prepare(args):
    """Save the 16 inputs and the scores the GFP study stored for them, then count FLOPs."""
    import pandas as pd
    import torch
    import gfp_audit
    args.out.mkdir(parents=True)
    ctx = gfp_audit.load_context(args.data_root, "test2k_s1", 2000, 5, HERE.parents[2] / "anatomy/leadfield_75_20k.mat")
    cases = [gfp_audit.load_case(ctx, i) for i in range(16)]
    eeg = torch.stack([c.noisy / c.noisy.abs().max() for c in cases]).numpy()
    stored = pd.read_csv(args.gfp / "0000-0500.csv").query("scaling == 'raw' and index < 16")
    stored = stored.pivot(index="index", columns="model", values="map_max_abs")
    np.savez(args.out / "inputs.npz", eeg=eeg, peak=[c.eeg_peak for c in cases], **{m: stored[m].to_numpy() for m in MODELS})
    counts = {}
    for name in MODELS:
        formula, recorded = matrix_flops(name), recorded_flops(name, args)
        if abs(recorded / formula - 1) > 0.01:
            raise ValueError(f"{name}: FLOP counts disagree, {formula} against {recorded}")
        counts[name] = dict(formula=formula, recorded=recorded)
    if counts["ViTESI 6L"]["formula"] != 4_955_392_000:
        raise ValueError("ViTESI differs from the count in #44")
    results = args.data_root / "model_training/results/ablation/a4"
    files = {f"ViTESI {d}L": next((results / f"depth{d}-workers4-s0/download/out/training").rglob("VIT_model.pt")) for d in (6, 3)}
    files["Original DeepSIF"] = args.deepsif_root / "model_weights/model_weights.pt"
    for name, path in files.items():
        counts[name]["checkpoint_bytes"] = path.stat().st_size
    (args.out / "static.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")


def run(args):
    if args.out.exists():
        raise SystemExit("Needs a new --out directory")
    common = ["--data-root", str(args.data_root), "--deepsif-root", str(args.deepsif_root), "--out", str(args.out),
              "--gfp", str(args.gfp)] + (["--quick"] if args.quick else [])
    subprocess.run([sys.executable, str(HERE), "prepare", *common], check=True)
    states = []
    for number in range(1 if args.quick else ROUNDS):
        for device in ("cuda", "cpu"):
            for name in MODELS[number:] + MODELS[:number]:
                states.append(dict(round=number, device=device, model=name, **wait_until_quiet()))
                record = args.out / f"round{number}-{device}-{name.replace(' ', '_')}.json"
                subprocess.run([sys.executable, str(HERE), "worker", *common, "--device", device, "--model", name,
                                "--round", str(number), "--record", str(record)], check=True)
                print("measured", number, device, name, flush=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE.parent, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE.parent, text=True)
    (args.out / "environment.json").write_text(json.dumps(
        dict(commit=commit, dirty=bool(dirty), before_each_process=states), indent=2) + "\n", encoding="utf-8")
    summarize(args)


def summarize(args):
    import pandas as pd
    records = [json.loads(p.read_text()) for p in sorted(args.out.glob("round*.json"))]
    static = json.loads((args.out / "static.json").read_text())
    rows = [dict(model=r["model"], device=r["device"], round=r["round"], ms=ms,
                 **{k: v for k, v in one.items() if k != "milliseconds"})
            for r in records for one in r["runs"] for ms in one["milliseconds"]]
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out / "passes.csv", index=False)
    key = ["device", "batch", "mode", "model"]
    table = frame.groupby(key).agg(
        median_ms=("ms", "median"), p5=("ms", lambda v: v.quantile(.05)), p95=("ms", lambda v: v.quantile(.95)),
        passes=("ms", "size"), working_mb=("working_bytes", lambda v: v.max() / 1e6), peak_mb=("peak_bytes", lambda v: v.max() / 1e6))
    rounds = frame.groupby([*key, "round"]).ms.median().unstack().add_prefix("round_")
    table = table.join(rounds)
    table.to_csv(args.out / "latency.csv")
    ratios = []
    for (device, batch, mode, model), row in table.iterrows():
        if model == "Original DeepSIF":
            continue
        other = table.loc[(device, batch, "default", "Original DeepSIF")]
        each = (other[rounds.columns] / row[rounds.columns]).astype(float)
        ratio = other.median_ms / row.median_ms
        verdict = ("faster" if ratio > 1.1 and (each > 1).all() else
                   "slower" if ratio < 1 / 1.1 and (each < 1).all() else "about the same")
        ratios.append(dict(device=device, batch=batch, mode=mode, model=model, deepsif_over_vitesi=ratio,
                           lowest_round=each.min(), highest_round=each.max(), verdict=verdict))
    ratios = pd.DataFrame(ratios)
    ratios.to_csv(args.out / "ratios.csv", index=False)
    sizes = pd.DataFrame({name: dict(parameters_m=next(r["parameters"] for r in records if r["model"] == name) / 1e6,
                                     weights_mb=next(r["weight_bytes"] for r in records if r["model"] == name) / 1e6,
                                     checkpoint_mb=v["checkpoint_bytes"] / 1e6, gflops=v["formula"] / 1e9,
                                     gflops_recorded=v["recorded"] / 1e9) for name, v in static.items()}).T
    sizes.to_csv(args.out / "sizes.csv")
    print(sizes.round(3).to_string(), table.round(2).to_string(), ratios.round(2).to_string(index=False), sep="\n\n")
    print("largest output difference", max(r["largest_output_difference"] for r in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "prepare", "worker", "summarize"))
    for option in ("data-root", "deepsif-root", "gfp", "out"):
        parser.add_argument(f"--{option}", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--quick", action="store_true", help="one short round to test the script, not for reporting")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    dict(run=run, prepare=prepare, worker=worker, summarize=summarize)[args.action](args)


if __name__ == "__main__":
    main()
