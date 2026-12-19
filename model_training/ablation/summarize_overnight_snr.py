"""Verify paired overnight scores and render the meeting figure and tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SNRS = [5, 10, 15, 20]
COLORS = {
    "84d435c": "#007b83", "BrainForge train_5000": "#96551a",
    "A4 ViTESI depth 3": "#007b83", "A4 ViTESI depth 6": "#64a361",
    "Pretrained DeepSIF": "#8e4b93", "sLORETA": "#476786",
    "Fixed 5 dB ViTESI": "#aa5743", "Variable SNR ViTESI": "#253122",
}


def read_panel(root, name, count):
    panel = pd.concat([pd.read_csv(root / f"test2k_s1-{snr}db.csv") for snr in SNRS], ignore_index=True)
    panel["panel"] = name
    for (_, model), rows in panel.groupby(["metric", "model"]):
        by_snr = {snr: rows[rows.snr_db == snr].set_index("sample_id") for snr in SNRS}
        expected = by_snr[5].index
        if len(expected) != count or expected.has_duplicates:
            raise ValueError(f"{model}: expected {count} unique sample IDs")
        for snr, case in by_snr.items():
            if not case.index.equals(expected) or not np.allclose(case.realized_snr_db, snr, atol=1e-4):
                raise ValueError(f"{model}: unpaired IDs or bad realized SNR at {snr} dB")
    matches = panel.groupby(["snr_db", "metric", "model"]).sample_id.apply(tuple)
    if any(rows.nunique() != 1 for _, rows in matches.groupby(level=0)):
        raise ValueError("Model panels contain different paired IDs")
    return panel


def paired_training(panel):
    rows = []
    for snr in SNRS:
        case = panel[panel.snr_db == snr].pivot(index="sample_id", columns="model", values=["LE_mm", "time_err_ms"])
        row = {"snr_db": snr, "n": len(case)}
        for metric in ("LE_mm", "time_err_ms"):
            delta = (case[(metric, "Variable SNR ViTESI")] - case[(metric, "Fixed 5 dB ViTESI")]).to_numpy()
            rng = np.random.default_rng(0)
            boot = np.concatenate([delta[rng.integers(0, len(delta), (100, len(delta)))].mean(axis=1)
                                   for _ in range(50)])
            lower, upper = np.quantile(boot, [.025, .975])
            row.update({metric + "_delta": delta.mean(), metric + "_lo": lower, metric + "_hi": upper})
        rows.append(row)
    return pd.DataFrame(rows)


def draw(table, out):
    panels = [
        ("Frozen historical", "historical", "Historical scorer"),
        ("Frozen benchmark", "whole_cortex", "Frozen models · SEREEGA"),
        ("Matched training", "whole_cortex", "Matched training · SEREEGA"),
        ("NMM pilot", "whole_cortex", "NMM spike pilot"),
    ]
    panels = [panel for panel in panels if panel[0] in table.panel.values]
    columns = 2 if len(panels) == 4 else len(panels)
    rows_count = 2 if len(panels) == 4 else 1
    fig, axes = plt.subplots(rows_count, columns, figsize=(5 * columns, 5 * rows_count),
                             constrained_layout=True, squeeze=False)
    for ax, (panel, metric, title) in zip(axes.flat, panels):
        rows = table[(table.panel == panel) & (table.metric == metric)]
        if panel == "Matched training":
            # The frozen references saw these very same cases and sensor noise draws.
            references = table[(table.panel == "Frozen benchmark") &
                               table.model.isin(["sLORETA", "Pretrained DeepSIF"])]
            rows = pd.concat([rows, references], ignore_index=True)
        for model, group in rows.groupby("model", sort=False):
            style = "--" if "depth 6" in model or model.startswith("Fixed") else "-"
            ax.plot(group.snr_db, group.mean_LE_mm, color=COLORS.get(model), linestyle=style, marker="o",
                    linewidth=2, markersize=4, label=model)
        if metric == "historical":
            ax.axhline(5.07, color="#898989", linestyle=":", label="Thesis reported 5.07 mm")
        ylabel = "Mean neighbourhood LE (mm)" if metric == "historical" else "Mean dominant-source LE (mm)"
        ax.set(title=title, xlabel="Sensor SNR (dB)", ylabel=ylabel, xticks=SNRS)
        ax.grid(axis="y", alpha=.18)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), frameon=False, fontsize=8, ncols=2)
        ax.spines[["right", "top"]].set_visible(False)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    fig.savefig(out / "localization-vs-snr.png", dpi=200, facecolor="white")
    fig.savefig(out / "localization-vs-snr.pdf", facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--matched", type=Path)
    p.add_argument("--nmm", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = read_panel(args.frozen, "Frozen benchmark", 2000)
    frozen.loc[frozen.metric == "historical", "panel"] = "Frozen historical"
    panels = [frozen]
    if args.matched:
        matched = read_panel(args.matched, "Matched training", 2000)
        for snr in SNRS:
            joint = pd.concat([frozen[frozen.snr_db == snr], matched[matched.snr_db == snr]])
            if joint.groupby("model").sample_id.apply(tuple).nunique() != 1:
                raise ValueError("Frozen and matched panels differ in sample order")
        paired_training(matched).to_csv(args.out / "paired-training-deltas.csv", index=False)
        panels.append(matched)
    if args.nmm:
        nmm = pd.read_csv(args.nmm)
        nmm["panel"] = "NMM pilot"
        index_by_condition = nmm.groupby(["model", "snr_db"]).sample_id.apply(tuple)
        if index_by_condition.nunique() != 1 or not np.allclose(nmm.snr_db, nmm.realized_snr_db, atol=1e-4):
            raise ValueError("NMM scores have unpaired cases or bad realized SNR")
        panels.append(nmm)
    scores = pd.concat(panels, ignore_index=True)
    if not np.isfinite(scores[["LE_mm", "time_err_ms"]]).all().all():
        raise ValueError("Non-finite scores")
    table = scores.groupby(["panel", "metric", "model", "snr_db"], sort=False).agg(
        n=("LE_mm", "size"), mean_LE_mm=("LE_mm", "mean"),
        median_LE_mm=("LE_mm", "median"), mean_time_error_ms=("time_err_ms", "mean"),
    ).reset_index()
    table.to_csv(args.out / "results.csv", index=False)
    draw(table, args.out)


if __name__ == "__main__":
    main()
