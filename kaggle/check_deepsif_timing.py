"""Verify the full-size DeepSIF timing notebook and estimate its session budget."""

import argparse
import hashlib
import json
import math
from pathlib import Path


EPOCHS = 100
STEPS_PER_EPOCH = 750
METRICS = {"LE_mm", "AUC", "nMSE", "PSNR", "time_err_ms"}
STAGES = {
    "install", "build_model_folder", "train_DEEPSIF",
    "generate_train8k_s0", "fingerprint_train8k_s0", "generate_test2k_s1", "fingerprint_test2k_s1",
    "eval_train8k_s0_heldout", "eval_test2k_s1",
}


def estimate(out, profile_path):
    job = json.loads((out / "job_manifest.json").read_bytes())
    profile_raw = profile_path.read_bytes()
    profile = json.loads(profile_raw)
    stages = {stage["stage"]: stage for stage in job["stages"]}
    if (
        job["status"] != "passed" or job["args"]["job"] != "timing"
        or job["args"]["model"] != "DEEPSIF" or job["environment"]["git_dirty"]
        or job["training_profile"] != profile
        or job["training_profile_sha256"] != hashlib.sha256(profile_raw.replace(b"\r\n", b"\n")).hexdigest()
        or set(stages) != STAGES or len(stages) != len(job["stages"])
        or any(stage["returncode"] != 0 for stage in stages.values())
    ):
        raise ValueError("Expected a successful timing job on the locked DeepSIF profile")
    training = stages["train_DEEPSIF"]
    for split, summary in job["results"].items():
        if summary["n"] != 2000 or not all(math.isfinite(summary[metric]) for metric in METRICS):
            raise ValueError(f"Invalid full-sized evaluation for {split}")
    if set(job["results"]) != {"heldout", "test2k_s1"}:
        raise ValueError("Expected both frozen evaluation splits")

    progress = [json.loads(line) for line in (out / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    events = [row["progress"] for row in progress if row["stage"] == "train_DEEPSIF" and row["kind"] == "TRAIN_PROGRESS"]
    starts = [row for row in events if row["event"] == "epoch_start"]
    valid = [row for row in events if row["event"] == "validation_end"]
    ended = [row for row in events if row["event"] == "train_end"]
    if (
        [row["step"] for row in starts] != [0, STEPS_PER_EPOCH]
        or [row["step"] for row in valid] != [STEPS_PER_EPOCH, STEPS_PER_EPOCH * 2]
        or [row["step"] for row in ended] != [STEPS_PER_EPOCH * 2]
        or not all(math.isfinite(row["metrics"]["validation_loss"]) for row in valid)
    ):
        raise ValueError("Expected traces from two uninterrupted full training and validation epochs")

    # The gap between epoch starts includes the first checkpoint write and data-loader reset.
    epoch_one_s = starts[1]["elapsed_s"] - starts[0]["elapsed_s"]
    # The train-end event follows the final checkpoint callbacks. The stage duration also
    # includes initial setup and exporting the validation-selected torch weights.
    epoch_two_s = ended[0]["elapsed_s"] - starts[1]["elapsed_s"]
    if not all(math.isfinite(value) and value > 0 for value in (epoch_one_s, epoch_two_s)):
        raise ValueError("Invalid epoch timing")
    prep_export_s = max(0, training["elapsed_s"] - epoch_one_s - epoch_two_s)
    other_s = sum(stage["elapsed_s"] for name, stage in stages.items() if name != "train_DEEPSIF")
    steady_s = epoch_one_s + (EPOCHS - 1) * epoch_two_s + prep_export_s
    slow_s = EPOCHS * max(epoch_one_s, epoch_two_s) + prep_export_s
    return {
        "epoch_one_s": epoch_one_s, "epoch_two_s": epoch_two_s,
        "setup_export_and_evaluation_s": prep_export_s + other_s,
        "projected_train_and_export_h": steady_s / 3600,
        "projected_all_stages_h": (steady_s + other_s) / 3600,
        "slow_epoch_projected_all_stages_h": (slow_s + other_s) / 3600,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Downloaded timing notebook out/ directory")
    parser.add_argument("--profile", type=Path, default=Path(__file__).with_name("deepsif_training_profile.json"))
    args = parser.parse_args()
    print(json.dumps(estimate(args.out, args.profile), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
