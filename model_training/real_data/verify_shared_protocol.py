"""Replay the M2-R timing study through `shared_protocol` and compare with its published tables.

Runs the unchanged runner from a `real-data/interictal-nmm` checkout with only its scoring
function replaced. Nothing is written inside that checkout. If --out already holds a replay of
this exact module, only the comparison runs.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]
KEY = ["sample_id", "arm", "snr_db", "model", "protocol", "event"]
PEAK_COLUMNS = ["auprc", "auc", "energy_fraction", "prevalence", "active_regions", "map_precision", "map_recall",
                "map_f1", "map_empty", "map_symmetric_le_mm", "map_peak_distance_mm", "map_max_abs"]


def indexed(frame):
    frame = frame.assign(event=frame.event.fillna("")).set_index(KEY).sort_index()
    if not frame.index.is_unique:
        raise ValueError("Duplicate score rows")
    return frame


def compare(expected, actual, columns):
    if not expected.index.equals(actual.index) or not (expected.eeg_sha256 == actual.eeg_sha256).all():
        raise ValueError("Rows or EEG inputs differ")
    worst = {}
    for name in columns:
        left, right = expected[name].to_numpy(float), actual[name].to_numpy(float)
        np.testing.assert_allclose(right, left, rtol=1e-6, atol=1e-9, err_msg=name)
        worst[name] = float(np.nanmax(np.abs(left - right), initial=0))
    return dict(rows=len(expected), largest_difference=worst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("nmm-worktree", "reference-root", "deepsif-root", "m2r", "timing", "deepsif-rule", "out"):
        parser.add_argument(f"--{option}", required=True, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    module = HERE / "model_training/real_data"
    code = {name: sha256((module / name).read_bytes()).hexdigest() for name in ("shared_protocol.py", "common_peak.py")}
    stamp = args.out / "scorer_sha256.json"
    if not args.out.exists():
        replay(args)
        stamp.write_text(json.dumps(code, indent=2) + "\n", encoding="utf-8")
    elif json.loads(stamp.read_text()) != code:
        parser.error("The scorer changed since this replay. Use a new --out directory")
    report(args, code)


def replay(args):
    # The runner's own modules must come from its checkout. The shared protocol exists only here.
    sys.path[:] = [str(args.nmm_worktree), str(HERE)] + [p for p in sys.path if p not in ("", str(HERE))]
    sys.dont_write_bytecode = True
    os.chdir(args.nmm_worktree)
    from model_training.real_data import m2r_timing, shared_protocol

    if not Path(m2r_timing.__file__).is_relative_to(args.nmm_worktree):
        raise ValueError("Loaded the runner from the wrong checkout")

    def score(estimate, eeg, sources, distances, _map_score):
        return shared_protocol.score_case(
            estimate, eeg, [shared_protocol.Source(s["rank"], s["patch"], s["trace"], s["peak"]) for s in sources],
            distances, active_levels=m2r_timing.ACTIVE_LEVELS)

    m2r_timing.score_estimate = score
    sys.argv = ["m2r_timing", "--reference-root", str(args.reference_root), "--deepsif-root", str(args.deepsif_root),
                "--m2r", str(args.m2r), "--out", str(args.out)]
    m2r_timing.main()


def report(args, code):
    new = indexed(pd.read_csv(args.out / "per_case.csv"))
    published = indexed(pd.read_csv(args.timing / "per_case.csv"))
    protocol = new.index.get_level_values("protocol")
    primary = new[protocol != "deepsif_corrected"].copy()
    # The published multi-peak rows left this column blank. The shared module fills it in.
    added = published.map_empty.isna()
    if set(published.index[added].get_level_values("protocol")) != {"eeg_peaks"}:
        raise ValueError("Unexpected blank map_empty values")
    if not (primary.map_empty[added] == (published.active_regions[added] == 0)).all():
        raise ValueError("map_empty disagrees with the published region counts")
    primary.loc[added, "map_empty"] = np.nan
    report = {"published": compare(published, primary,
                                   ["sample", "n_maps", "n_active", "own_recall", "recall_strong", "recall_weak",
                                    *PEAK_COLUMNS])}

    scratch = pd.read_csv(args.deepsif_rule / "per_case.csv").query("protocol == 'deepsif_scaled'")
    dropped = int(scratch.own_recall.isna().sum())
    # The scratch rule leaves a missed source undefined. The approved rule scores it as zero.
    scratch = scratch.assign(protocol="deepsif_corrected", own_recall=scratch.own_recall.fillna(0),
                             map_forward_le_mm=scratch.map_symmetric_le_mm)
    window = new[protocol == "deepsif_corrected"]
    report["deepsif_corrected"] = compare(indexed(scratch), window,
                                          ["active_regions", "own_recall", "map_precision", "map_forward_le_mm"])
    if dropped != int(window.map_empty.sum()):
        raise ValueError("Missed-source counts differ")
    report["deepsif_corrected"]["missed_sources_now_zero"] = dropped
    git = lambda root: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    report["scorer_sha256"] = code
    report["commits"] = dict(runner=git(args.nmm_worktree), protocol_parent=git(HERE))
    (args.out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
