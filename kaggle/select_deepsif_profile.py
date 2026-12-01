"""Select the matched DeepSIF loader profile from a completed Kaggle benchmark."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def select_profile(out):
    raw = (out / "benchmark/benchmark.json").read_bytes()
    benchmark = json.loads(raw)
    job = json.loads((out / "job_manifest.json").read_text(encoding="utf-8"))
    stages = {stage["stage"]: stage for stage in job["stages"]}
    args = job["args"]
    if (
        job["status"] != "passed" or args["job"] != "benchmark" or args["model"] != "DEEPSIF"
        or benchmark["status"] != "passed" or benchmark != job["results"] or benchmark["dataset_size"] != 8000
        or job["environment"]["git_dirty"] or job["environment"]["gpu_used"] != [benchmark["gpu"]]
        or job["environment"]["torch"] != benchmark["torch"]
        or stages["fingerprint_train8k_s0"]["returncode"] != 0
        or stages["benchmark"]["returncode"] != 0
    ):
        raise ValueError("Expected a clean Kaggle benchmark with the full frozen dataset and one GPU")

    trials = benchmark["trials"]
    repeats = benchmark["repeats"]
    steps = benchmark["measured_batches"]
    if repeats < 2 or steps < 32:
        raise ValueError("Repeated timed trials are required")
    candidates = {}
    for name, summary in benchmark["profiles"].items():
        rows = [trial for trial in trials if trial["name"] == name]
        if sorted(row["repeat"] for row in rows) != list(range(repeats)):
            raise ValueError(f"Missing or duplicate trials for {name}")
        options = summary["profile"]
        if not summary["eligible"] or not all(
            row["eligible"] and row["batch_parity"] and row["loss_parity"]
            and row["prediction_probe_parity"] and row["profile"] == options for row in rows
        ):
            continue
        if options["num_workers"] != 4 or not options["persistent_workers"]:
            raise ValueError(f"{name} does not preserve the incumbent worker noise streams")
        epoch_times = [
            750 * row["elapsed_s"] / steps + 250 * row["validation_s"] / row["validation_batches"]
            for row in rows
        ]
        if not all(math.isfinite(seconds) and seconds > 0 for seconds in epoch_times):
            raise ValueError(f"Invalid epoch timing for {name}")
        candidates[name] = {
            "profile": options, "projected_epoch_s": median(epoch_times),
            "projected_100_epoch_h": median(epoch_times) / 36,
            "slow_repeat_100_epoch_h": max(epoch_times) / 36,
        }

    if "incumbent" not in candidates:
        raise ValueError("Incumbent failed the parity gate")
    winner = min(candidates, key=lambda name: (candidates[name]["projected_epoch_s"], name != "incumbent"))
    return {
        **candidates[winner]["profile"],
        "batch_size": 8, "devices": 1, "precision": "32-true",
        "selected": winner, "gpu": benchmark["gpu"], "torch": benchmark["torch"],
        "benchmark_commit": job["environment"]["git_commit"],
        "benchmark_sha256": hashlib.sha256(raw).hexdigest(),
        "eligible_estimates": candidates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Downloaded notebook out/ directory")
    args = parser.parse_args()
    print(json.dumps(select_profile(args.out), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
