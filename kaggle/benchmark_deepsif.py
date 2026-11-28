"""Screen matched DeepSIF loader settings while checking parity against the incumbent."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import time

import numpy as np
import psutil
import torch
from pytorch_lightning import seed_everything
from torch.utils.data import DataLoader, Dataset, random_split

# Reuse the existing benchmark's repository/import setup.
from benchmark_training import EsiDatasetds_new, CosineSimilarityLoss
from models.deepsif import DeepSIFpl


class Indexed(Dataset):
    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        return self.subset.indices[index], *self.subset[index]


def profile(workers=4, pin=True, persistent=True, prefetch=1):
    return {
        "num_workers": workers,
        "pin_memory": pin,
        "persistent_workers": persistent and workers > 0,
        **({"prefetch_factor": prefetch} if workers else {}),
    }


def digest_batch(fingerprints, ids, eeg, target):
    for key, tensor in zip(fingerprints, (ids, eeg, target)):
        fingerprints[key].update(tensor.contiguous().numpy().tobytes())


def resources():
    shm = shutil.disk_usage("/dev/shm") if Path("/dev/shm").exists() else None
    return {
        "cpu_percent": psutil.cpu_percent(),
        "ram_used_mib": psutil.virtual_memory().used / 2**20,
        "shm_used_mib": shm.used / 2**20 if shm else None,
        "shm_total_mib": shm.total / 2**20 if shm else None,
    }


def trial(dataset, options, repeat, *, warmup, steps, val_steps, progress):
    seed_everything(0, workers=True)
    train_size = int(len(dataset) * .75)
    train, val = random_split(dataset, [train_size, len(dataset) - train_size])
    train_loader = DataLoader(Indexed(train), batch_size=8, shuffle=True, **options)
    val_loader = DataLoader(Indexed(val), batch_size=8, shuffle=False, **options)
    model = DeepSIFpl(num_sensor=75, num_source=994, temporal_input_size=500,
                      optimizer=torch.optim.Adam, lr=.001, criterion=CosineSimilarityLoss())
    model = model.cuda().train()
    optimizer = model.configure_optimizers()

    fingerprints = {k: hashlib.sha256() for k in ("ids", "eeg", "target")}
    start = time.perf_counter()
    iterator = iter(train_loader)
    iterator_start_s = time.perf_counter() - start
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    for _ in range(warmup):
        ids, eeg, target = next(iterator)
        digest_batch(fingerprints, ids, eeg, target)
        optimizer.zero_grad(set_to_none=True)
        loss = model.criterion(model(eeg.cuda(non_blocking=options["pin_memory"]).float()),
                               target.cuda(non_blocking=options["pin_memory"]).float())
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - wall_start

    torch.cuda.reset_peak_memory_stats()
    losses, waits, events, observed = [], [], [], [resources()]
    start = time.perf_counter()
    for i in range(steps):
        wait_started = time.perf_counter()
        _, eeg, target = next(iterator)
        waits.append(time.perf_counter() - wait_started)
        a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record()
        eeg = eeg.cuda(non_blocking=options["pin_memory"]).float()
        target = target.cuda(non_blocking=options["pin_memory"]).float()
        b.record()
        optimizer.zero_grad(set_to_none=True)
        loss = model.criterion(model(eeg), target)
        loss.backward()
        optimizer.step()
        c.record()
        events.append((a, b, c))
        losses.append(loss.detach())
        if (i + 1) % 16 == 0 or i + 1 == steps:
            observation = resources()
            observed.append(observation)
            elapsed = time.perf_counter() - start
            progress("trial_progress", repeat=repeat, profile=options, batch=i + 1, batches=steps,
                     elapsed_s=elapsed, batches_per_s=(i + 1) / elapsed,
                     remaining_s_estimate=(steps - i - 1) * elapsed / (i + 1), **observation)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    train_losses = torch.stack(losses).cpu()
    peak_allocated = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20

    del iterator, train_loader
    validation_fingerprints = {k: hashlib.sha256() for k in fingerprints}
    validation_losses, validation_probes = [], []
    model.eval()
    start = time.perf_counter()
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    validation = iter(val_loader)
    with torch.inference_mode():
        for _ in range(val_steps):
            ids, eeg, target = next(validation)
            prediction = model(eeg.cuda(non_blocking=options["pin_memory"]).float())
            validation_losses.append(model.criterion(prediction, target.cuda(non_blocking=options["pin_memory"]).float()))
            validation_probes.append(prediction[:, ::59, ::23].contiguous())
    torch.cuda.synchronize()
    validation_s = time.perf_counter() - start
    del validation, val_loader
    # Replay the actual validation inputs outside the timing window.
    torch.set_rng_state(torch_state)
    np.random.set_state(numpy_state)
    probe_loader = DataLoader(Indexed(val), batch_size=8, shuffle=False, **options)
    probe = iter(probe_loader)
    for _ in range(val_steps):
        digest_batch(validation_fingerprints, *next(probe))
    del probe, probe_loader
    losses_val = torch.stack(validation_losses).cpu()
    validation_values = torch.stack(validation_probes).cpu()
    if not all(torch.isfinite(x).all() for x in (train_losses, losses_val, validation_values)):
        raise RuntimeError("Nonfinite benchmark participant")

    result = {
        "repeat": repeat, "profile": options, "train_fingerprints": {k: v.hexdigest() for k, v in fingerprints.items()},
        "validation_probe_fingerprints": {k: v.hexdigest() for k, v in validation_fingerprints.items()},
        "iterator_start_s": iterator_start_s, "warmup_s": warmup_s, "elapsed_s": elapsed,
        "samples_per_s": steps * 8 / elapsed, "loader_wait_s": sum(waits),
        "mean_transfer_ms": statistics.mean(a.elapsed_time(b) for a, b, _ in events),
        "mean_compute_ms": statistics.mean(b.elapsed_time(c) for _, b, c in events),
        "peak_allocated_mib": peak_allocated, "peak_reserved_mib": peak_reserved, "resources": observed,
        "validation_s": validation_s, "validation_batches": val_steps,
        "train_losses": train_losses.tolist(), "validation_losses": losses_val.tolist(),
    }
    del optimizer, model, losses, events, validation_losses, validation_probes
    gc.collect()
    torch.cuda.empty_cache()
    return result, validation_values


def match(candidate, reference):
    a, a_pred = candidate
    b, b_pred = reference
    same_batches = all(a[key] == b[key] for key in ("train_fingerprints", "validation_probe_fingerprints"))
    same_losses = all(torch.allclose(torch.tensor(a[key]), torch.tensor(b[key]), rtol=1e-4, atol=1e-6)
                      for key in ("train_losses", "validation_losses"))
    same_predictions = torch.allclose(a_pred, b_pred, rtol=1e-4, atol=1e-6)
    return {
        "batch_parity": same_batches,
        "loss_parity": same_losses,
        "prediction_probe_parity": same_predictions,
        # Turning persistence off reseeds workers at the next epoch; the short trial covers one epoch.
        "eligible": same_batches and same_losses and same_predictions
        and a["profile"]["num_workers"] == 4 and a["profile"]["persistent_workers"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simu-folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expected exactly one visible CUDA GPU")
    torch.set_float32_matmul_precision("highest")

    folder = args.simu_folder.resolve()
    n = 100 if args.smoke else 8000
    dataset = EsiDatasetds_new(str(folder.parents[4]), str(folder / f"{folder.name}fsav_994_config.json"),
                               folder.name, "fsav_994", "standard_1020", n, 5,
                               {"white": 1., "pink": 0.}, norm="linear")
    if len(dataset) != n:
        raise SystemExit(f"Incorrect benchmark dataset length: {len(dataset)} (expected {n})")
    warmup, steps, val_steps, repeats = (1, 2, 1, 1) if args.smoke else (8, 32, 8, 2)
    args.out.mkdir(parents=True, exist_ok=False)

    def progress(event, **data):
        record = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, **data}
        line = json.dumps(record, allow_nan=False)
        with (args.out / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print("DEEPSIF_BENCH " + line, flush=True)

    benchmark = {"status": "running", "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                 "cpu_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
                 "local_data_path": str(folder), "dataset_size": n, "warmup_batches": warmup,
                 "measured_batches": steps, "repeats": repeats, "trials": []}

    def save():
        (args.out / "benchmark.json").write_text(json.dumps(benchmark, indent=2, allow_nan=False) + "\n")

    candidates = {
        "incumbent": profile(), "workers0": profile(workers=0, pin=False), "workers2": profile(workers=2),
        "no_pin": profile(pin=False), "no_persistence": profile(persistent=False), "prefetch2": profile(prefetch=2),
    }
    if not args.smoke and benchmark["cpu_affinity"] >= 4:
        candidates["workers6"] = profile(workers=6)
    if args.smoke:
        candidates = {name: candidates[name] for name in ("incumbent", "workers0", "no_pin")}
    incumbent = []
    try:
        summaries = {}
        for name, options in candidates.items():
            rows = []
            for repeat in range(repeats):
                progress("trial_start", name=name, repeat=repeat, profile=options)
                candidate = trial(dataset, options, repeat, warmup=warmup, steps=steps, val_steps=val_steps, progress=progress)
                if name == "incumbent":
                    incumbent.append(candidate)
                row = candidate[0]
                row.update(name=name, **match(candidate, incumbent[0]))
                rows.append(row)
                benchmark["trials"].append(row)
                save()
                progress("trial_end", name=name, repeat=repeat, samples_per_s=row["samples_per_s"],
                         eligible=row["eligible"], batch_parity=row["batch_parity"], loss_parity=row["loss_parity"])
            summaries[name] = {"samples_per_s": statistics.median(row["samples_per_s"] for row in rows),
                               "eligible": all(row["eligible"] for row in rows), "profile": options}
        if not summaries["incumbent"]["eligible"]:
            raise RuntimeError("Incumbent repetitions failed parity")
        winner = max((k for k in summaries if summaries[k]["eligible"]), key=lambda k: summaries[k]["samples_per_s"])
        benchmark.update(status="passed", selected=winner, profiles=summaries)
        progress("benchmark_end", selected=winner, **summaries[winner])
    except BaseException as error:
        benchmark.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
