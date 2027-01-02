"""Run steps 1 and 2 of nmm_benchmark/TRAINING_PLAN.md on the laptop and apply the plan's written rules. Never step 3 or M4.

    python -m model_training.real_data.run_training_steps --library DIR --start start-6l.pt --sereega-folder .../simu/train8k_s0 --out DIR

Finished runs are kept. A run that was interrupted has to be moved away first, because it starts again from its first epoch.
"""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time

START = "532cbeee32130b0c6145c42f676177f06aca509e4ecf5eef3ae09ac764997ca6"
RATES, NEAR, MIN_FREE_GB = ("1e-4", "3e-4"), .002, 9


def choose_rate(start, loss):
    """`loss[rate][arm]` is the validation loss after epoch 3, or None if a gradient was not finite. Lower is better."""
    out = {r: loss[r]["nmm"] is None or loss[r]["sereega"] is None or loss[r]["nmm"] >= start for r in RATES}
    low, high = RATES
    left = [r for r in RATES if not out[r]]
    if not left:
        return None, "no rate remains"
    if len(left) == 2:
        chosen = low if abs(loss[low]["nmm"] - loss[high]["nmm"]) < NEAR else min(RATES, key=lambda r: loss[r]["nmm"])
    else:
        chosen = left[0]
    if chosen == high and loss[high]["sereega"] - start > NEAR:
        if out[low]:
            return None, ".0003 damages the control and .0001 is out"
        if loss[low]["sereega"] - start <= NEAR:
            return low, ".0003 damages the control"
    return chosen, "lower loss, or .0001 if nearly equal" if len(left) == 2 else "the other rate is out"


def free_gb():
    class Status(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ("a", "free", "b", "c", "d", "e", "f")]
    s = Status()
    s.n = ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.free / 2**30


def run(args, name, arm, seed, rate, epochs):
    out, log = args.out / name, args.out / f"{name}.log"
    if out.exists():
        if "checkpoint_sha256" not in json.loads((out / "manifest.json").read_text()):
            raise SystemExit(f"STOP: {name} was interrupted. Move it away first")
    else:
        for _ in range(20):
            if free_gb() >= MIN_FREE_GB:
                break
            time.sleep(30)
        else:
            raise SystemExit(f"STOP: only {free_gb():.1f} GB of memory is free, {MIN_FREE_GB} are needed")
        command = [sys.executable, "-P", "-m", "model_training.real_data.finetune_nmm", "--arm", arm, "--library", str(args.library),
                   "--start", str(args.start), "--start-sha256", START, "--depth", "6", "--seed", str(seed), "--learning-rate", rate,
                   "--epochs", str(epochs), "--workers", str(args.workers[arm == "sereega"]), "--out", str(out)]
        with log.open("x") as stream:
            code = subprocess.run(command + (["--sereega-folder", str(args.sereega_folder)] if arm == "sereega" else []),
                                  stdout=stream, stderr=subprocess.STDOUT).returncode
        if code:
            if "STOP: a gradient is not finite" in log.read_text(errors="replace"):
                return None
            raise SystemExit(f"STOP: {name} failed, see {log}")
    rows = [json.loads(line) for line in (out / "progress.jsonl").read_text().splitlines()]
    print(time.strftime("%H:%M"), name, "finished", flush=True)
    return [r["validation_loss"] for r in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("library", "start", "sereega-folder", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--workers", type=int, nargs=2, default=(2, 4), metavar=("NMM", "CONTROL"),
                   help="loader processes. Fewer need less memory and more time. The cases stay the same")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no automatic sleep while this program runs
    curves = {r: {a: run(args, f"rate-{r}-{a}", a, 2, r, 3) for a in ("nmm", "sereega")} for r in RATES}
    starts = [c[0] for arms in curves.values() for c in arms.values() if c]
    if not starts or max(starts) - min(starts) > 1e-6:
        raise SystemExit(f"STOP: the start weights do not score the same in every run: {starts}")
    loss = {r: {a: c and c[3] for a, c in arms.items()} for r, arms in curves.items()}
    rate, why = choose_rate(starts[0], loss)
    (args.out / "rate.json").write_text(json.dumps(dict(start=starts[0], after_epoch_3=loss, chosen=rate, why=why), indent=1))
    print("rate", rate, why, "start", starts[0], loss, flush=True)
    if rate is None:
        raise SystemExit("STOP: " + why)
    for seed in (0, 1):
        for arm in ("nmm", "sereega"):
            curve = run(args, f"6l-{arm}-s{seed}", arm, seed, rate, 30)
            if curve is None:
                raise SystemExit("STOP: a gradient was not finite")
            if (arm, seed) == ("nmm", 0) and min(curve[1:]) >= curve[0]:
                raise SystemExit("STOP: no epoch of 6L NMM seed 0 beats the start weights")
    print("steps 1 and 2 finished", flush=True)


if __name__ == "__main__":
    main()
