"""Average precision of the finished training runs on the validation foci, and what the plan allows next. Opens no test focus.

    python -m model_training.real_data.validation_ap --library DIR --runs RUN_DIR ... --out NEW.json

Give every planned run at once. The rule and the table are in nmm_benchmark/TRAINING_PLAN.md, "M4 rule". The number that
decides follows M4's main cell: 15 dB background, largest EEG peak, mean over the four noise levels, then cases, then foci.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from model_training.models.vit import EEGViT
from model_training.real_data.common_peak import observed_peak, score_peak_map
from model_training.real_data.ictal_evaluator import sha256
from model_training.real_data.nmm_training import Library, ValidationCases

MAIN = "bg15"
PLANNED = {(6, False): {0, 1}, (3, True): {0}}  # (depth, flips): seeds


def grouped(manifests):
    """{(depth, flips): {arm: {seed: name}}}. Fails unless every model has all planned runs with the same settings."""
    groups = {}
    for name, m in manifests.items():
        if m["smoke"] or "checkpoint_sha256" not in m or m["epochs_completed"] != m["epochs"]:
            raise ValueError(f"{name} is a smoke test or did not finish")
        arms = groups.setdefault((m["depth"], m["flips"]), dict(nmm={}, sereega={}))
        if m["seed"] in arms[m["arm"]]:
            raise ValueError(f"Two {m['arm']} runs with seed {m['seed']}")
        arms[m["arm"]][m["seed"]] = name
    if (6, False) not in groups:
        raise ValueError("The main test, 6L without flips, is missing")
    for model, arms in groups.items():
        if any(set(arms[a]) != PLANNED.get(model) for a in arms):
            raise ValueError(f"{model}: the runs are not the planned ones: {arms}")
    for key in ("learning_rate", "epochs", "cases", "batch_size", "library", "validation_foci"):
        if len({json.dumps(m[key]) for m in manifests.values()}) != 1:
            raise ValueError(f"The runs differ in {key}")
    return groups


def decision(difference):
    """`difference` maps each model to its NMM minus control AP. One row of the plan's table."""
    main, second = difference[6, False] > 0, difference.get((3, True), -1) > 0
    if main:
        return "Open M4 for 6L and 3L" if second else "Open M4 for 6L only"
    return "M4 stays closed. 3L alone needs a new written plan and Dasun's yes" if second else "M4 stays closed"


def score(weights, depth, cases):
    model = EEGViT(75, 994, depth=depth)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
    model.eval().cuda()
    distances, rows, truth = cases.library.distances, [], {}
    with torch.inference_mode(), threadpool_limits(1):
        for i, (focus, r, background, snr) in enumerate(cases.keys):
            eeg, source = cases[i]
            if (focus, r) not in truth:
                truth[focus, r] = np.flatnonzero(source.numpy().any(1))
            estimate = model(eeg[None].cuda())[0].cpu().numpy()
            rows.append(dict(focus=focus, replicate=r, background=background, snr_db=snr,
                             **score_peak_map(estimate[:, observed_peak(eeg.numpy())], truth[focus, r], distances)))
    return pd.DataFrame(rows)


def by_focus(rows, background=MAIN, metric="auprc"):
    cell = rows[rows.background == background]
    return cell.groupby(["focus", "replicate"])[metric].mean().groupby("focus").mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out exists")
    manifests = {str(d): json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in args.runs}
    groups, library = grouped(manifests), Library(args.library, "validation")
    if any(m["validation_foci"] != library.foci for m in manifests.values()):
        raise SystemExit("The library changed since the training")
    scores = {}
    for name, m in manifests.items():
        weights = Path(name) / "VIT_model.pt"
        if sha256(weights) != m["checkpoint_sha256"]:
            raise SystemExit(f"Weights changed since the training: {name}")
        scores[name] = score(weights, m["depth"], ValidationCases(library, m["flips"]))
    report, difference = {}, {}
    for (depth, flips), arms in groups.items():
        first = manifests[arms["nmm"][0]]
        start = score(first["start"], depth, ValidationCases(library, flips))
        mean = {a: pd.concat([by_focus(scores[n]) for n in runs.values()], axis=1).mean(axis=1) for a, runs in arms.items()}
        gap = mean["nmm"] - mean["sereega"]
        difference[depth, flips] = float(gap.mean())
        report[f"{depth}L{' with flips' if flips else ''}"] = dict(
            foci=len(gap), nmm=float(mean["nmm"].mean()), control=float(mean["sereega"].mean()), start=float(by_focus(start).mean()),
            nmm_minus_control=difference[depth, flips], foci_where_nmm_is_better=int((gap > 0).sum()),
            each_seed={a: {s: float(by_focus(scores[n]).mean()) for s, n in runs.items()} for a, runs in arms.items()})
    report = dict(models=report, decision=decision(difference), weights={n: m["checkpoint_sha256"] for n, m in manifests.items()})
    pd.concat([f.assign(run=Path(n).name) for n, f in scores.items()]).to_csv(args.out.with_suffix(".csv"), index=False)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
