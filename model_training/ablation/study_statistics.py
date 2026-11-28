"""Build the Objective 2 metric table and Holm-adjusted paired localization tests."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from a4_compare import METRICS, digest, interval, load_run as load_control
from a5_compare import load_variant, paired_compatible


DATASET = "test2k_s1"
KEYS = ["index", "id", "peak_time_ms", "erp_center_ms", "n_patch", "overlap"]
VIT_PARAMS = 3_565_538
VIT_FLOPS = 4_955_392_000


def read_evaluation(file):
    result = pd.read_csv(file).sort_values("index", ignore_index=True)
    if (list(result["index"]) != list(range(2000))
            or list(result["id"]) != list(range(1, 2001))
            or not np.isfinite(result[list(METRICS)]).all().all()):
        raise ValueError(f"Invalid test output: {file}")
    return result


def effect_test(deltas):
    # Round only for the rank statistic so negligible floating point differences
    # do not give distinct ranks to mathematically tied localization differences.
    ranked_deltas = np.round(deltas, 9)
    nonzero = ranked_deltas[ranked_deltas != 0]
    if len(nonzero):
        ranks = rankdata(np.abs(nonzero))
        effect = np.sum(np.sign(nonzero) * ranks) / ranks.sum()
        result = wilcoxon(ranked_deltas, zero_method="wilcox", method="asymptotic")
        statistic, p = result.statistic, result.pvalue
    else:
        effect, statistic, p = 0.0, 0.0, 1.0
    low, high = interval(deltas[:, None], 5000, 0).ravel()
    return dict(n_pairs=len(deltas), n_nonzero=len(nonzero), mean_delta_mm=deltas.mean(),
                median_delta_mm=np.median(deltas), ci_low_mm=low, ci_high_mm=high,
                signed_rank_biserial=effect, wilcoxon_statistic=statistic, p_raw=p)


def report_row(family, name, params, flops, file, baseline=None):
    scores = read_evaluation(file)
    row = dict(family=family, variant=name, dataset=DATASET, n=len(scores),
               parameters=params, matrix_flops_estimate=flops, training_seeds=1,
               training_seed_std=None, csv_sha256=digest(file))
    row.update(scores[list(METRICS)].mean().to_dict())
    paired = None
    if baseline is not None:
        reference = read_evaluation(baseline)
        pd.testing.assert_frame_equal(scores[KEYS], reference[KEYS])
        paired = dict(family=family, variant=name, dataset=DATASET,
                      reference_csv_sha256=digest(baseline),
                      variant_csv_sha256=row["csv_sha256"],
                      **effect_test((scores.LE_mm - reference.LE_mm).to_numpy()))
    return row, paired


def source_rows(root, lstm):
    rows = []
    for intervention in ("zero", "mean"):
        folder = root / "a1" / ("vit-val-84d435c" + ("-mean" if intervention == "mean" else ""))
        baseline = folder / "intact/per_sample.csv"
        rows.append(("A1", f"Local intact ViTESI ({intervention} run)", VIT_PARAMS, VIT_FLOPS,
                     baseline, None))
        variants = [f"L{layer}_all" for layer in range(6)] + [f"L0_H{head}" for head in range(8)]
        for variant in variants:
            rows.append(("A1", f"{variant} {intervention}", VIT_PARAMS, VIT_FLOPS,
                         folder / variant / "per_sample.csv", baseline))

    control = root / "a4/depth6-workers4-s0/download/out"
    baseline = control / f"eval/{DATASET}/per_sample.csv"
    rows.append(("A2/A4/A5", "Kaggle six-layer ViTESI", VIT_PARAMS, VIT_FLOPS, baseline, None))
    # Matrix products only. Each attention block has Q/K/V/output, two
    # feed-forward projections, and two token-by-token attention products.
    width, timepoints, hidden = 256, 500, 512
    feedforward = 2 * timepoints * 2 * width * hidden
    attention = 2 * (timepoints * 4 * width**2 + 2 * timepoints**2 * width)
    projections = 2 * timepoints * (75 + 994) * width
    assert projections + 6 * (attention + feedforward) == VIT_FLOPS
    for depth in (1, 2, 3, 4):
        folder = root / f"a4/depth{depth}-workers4-s0/download/out"
        rows.append(("A4", f"ViTESI depth {depth}", VIT_PARAMS - (6 - depth) * 527_104,
                     projections + depth * (attention + feedforward),
                     folder / f"eval/{DATASET}/per_sample.csv", baseline))
    for mixer, name in (("mean", "Global averaging"), ("window5", "Local averaging (±5)")):
        folder = root / f"a2/{mixer}-workers4-s0/download/out"
        rows.append(("A2", name, 1_986_530,
                     projections + 6 * feedforward, folder / f"eval/{DATASET}/per_sample.csv", baseline))

    cnn = root / "a5/cnn2604-workers4-s0/download/out"
    rows.append(("A5", "Matched CNN", 3_564_876, 3_564_876_000,
                 cnn / f"eval/{DATASET}/per_sample.csv", baseline))
    if lstm:
        paired_compatible(load_control(control), load_variant(lstm, "LSTM"))
        rows.append(("A5", "Matched LSTM", 3_557_700, 3_548_260_000,
                     lstm / f"eval/{DATASET}/per_sample.csv", baseline))
    return rows


def plot_retrained_localization(tests, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plotted = [row for row in tests if row["family"] in {"A2", "A4", "A5"}]
    means = np.array([row["mean_delta_mm"] for row in plotted])
    lower = np.array([row["ci_low_mm"] for row in plotted])
    upper = np.array([row["ci_high_mm"] for row in plotted])
    y = np.arange(len(plotted))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.axvline(0, linewidth=1, color="#78848b", linestyle="--")
    ax.errorbar(means, y, xerr=[means - lower, upper - means], fmt="o",
                color="#12576d", linewidth=1.5, capsize=3)
    ax.set(yticks=y, yticklabels=[row["variant"] for row in plotted],
           xlabel="Mean localization error difference vs six-layer ViTESI (mm)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.suptitle("Localization on the independent test set", fontsize=13)
    ax.set_title("95% paired sample-bootstrap intervals", fontsize=9, color="#4f5962", pad=8)
    fig.savefig(out / "retrained_localization.pdf")
    fig.savefig(out / "retrained_localization.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lstm", type=Path, help="Audited full LSTM out directory")
    parser.add_argument("--a3", type=Path, help="Paired A3 comparison.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, tests = [], []
    for spec in source_rows(args.root, args.lstm):
        row, paired = report_row(*spec)
        rows.append(row)
        if paired is not None:
            tests.append(paired)
    if args.a3:
        a3 = json.loads(args.a3.read_text())
        for dataset, scores in a3["datasets"].items():
            for model, values in scores["sample_means"].items():
                params, flops = ((VIT_PARAMS, VIT_FLOPS) if model == "VIT" else
                                 (3_557_700, 3_548_260_000))
                rows.append(dict(family="A3", variant=model, dataset=dataset, n=2000,
                                 parameters=params, matrix_flops_estimate=flops, training_seeds=1,
                                 training_seed_std=None, checkpoint_sha256=scores["ckpt_sha256"][model],
                                 **values))
    raw = np.array([row["p_raw"] for row in tests])
    order = np.argsort(raw)
    adjusted = np.clip(np.maximum.accumulate(raw[order] * np.arange(len(raw), 0, -1)), 0, 1)
    for test_index, value in zip(order, adjusted):
        tests[test_index]["p_holm"] = value
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "all_metrics.csv", index=False)
    pd.DataFrame(tests).to_csv(args.out / "paired_localization_tests.csv", index=False)
    plot_retrained_localization(tests, args.out)
    print(f"Wrote {len(rows)} metric rows and {len(tests)} paired localization tests")


if __name__ == "__main__":
    main()
