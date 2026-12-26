"""Turn finished M3 scores into the report: tables, figures and the paragraph chosen in advance for the outcome.

    python -m model_training.real_data.m3_report SCORES_DIR CASES_DIR OUT_DIR

Run m3_summary first. Reads scores only, so it takes seconds. If m3_measures has run, its secondary measures are added.
Anything other than the 240 planned foci is labelled REHEARSAL.
"""
import argparse
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from model_training.real_data.m3_summary import MAIN, MARGINS, REFERENCE, complete, interval, per_unit

HERE = Path(__file__).resolve().parent
TEXT, PLAN = HERE / "nmm_benchmark/M3_INTERPRETATION.md", HERE / "nmm_pilot/m3_foci.json"
MODELS = {"ViTESI 6L": "#257de0", "ViTESI 3L": "#f47230", REFERENCE: "#00b894", "sLORETA": "#f2a600"}
VITESI = ("ViTESI 6L", "ViTESI 3L")
NAMES = {REFERENCE: "DeepSIF"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
PAIRS = [("pair_ref", "0 ms, equal", "eeg_peak"), ("pair_native", "0 ms, native amplitude", "eeg_peak"),
         ("pair_10", "0 ms, 10-region patches", "eeg_peak"), ("pair_50ms", "50 ms", "eeg_peaks"), ("pair_50ms", "50 ms", "event_0.5"),
         ("pair_200ms", "200 ms", "eeg_peaks"), ("pair_200ms", "200 ms", "event_0.5")]
RULES = {"eeg_peak": "largest EEG peak", "eeg_peaks": "all EEG peaks (main)", "event_0.5": "known spike times"}
AP, LE = "auprc", "map_symmetric_le_mm"
PERCENT = ("map_precision", "map_recall", "map_f1")


def number(metric, v, sign=False):
    if pd.isna(v):
        return "–"
    s = "+" if sign else ""
    text = f"{v:{s}.3f}" if metric == AP else f"{100 * v:{s}.1f}" if metric in PERCENT else f"{v:{s}.2f}" if metric == LE else f"{v:{s}.1f}"
    return text.replace("-", "−")


def span(metric, row, unit=""):
    return f"{number(metric, row['mean'], True)}{unit} [{number(metric, row['low'], True)}, {number(metric, row['high'], True)}]"


def status(check):
    """Met, outside or undecided, as fixed in M3_INTERPRETATION.md."""
    margin = check["margin"]
    if check["passes"]:
        return "met"
    beyond = check["high"] <= margin if margin < 0 else check["low"] >= margin
    return "outside" if beyond else "undecided"


def outcome(states):
    met = states.count("met")
    if met == 2:
        return "Both margins met"
    if met == 1:
        return "One margin met"
    return "Neither margin met" if "outside" in states else "Inconclusive"


def against_zero(name, check, higher_is_better):
    if check["low"] <= 0 <= check["high"]:
        return f"the {name} interval includes zero"
    better = (check["mean"] > 0) == higher_is_better
    return f"the {name} interval excludes zero, in favour of {'ViTESI' if better else 'DeepSIF'}"


def paragraph(model, result, text):
    checks, beside = result["checks"], result["report_beside"]
    states = {m: status(checks[m]) for m in MARGINS}
    title = outcome(list(states.values()))
    body = re.search(rf"^### {title}\n\n(.+?)\n\n", text, re.M | re.S).group(1)
    names = {AP: "average precision", LE: "distance"}
    met = next((m for m in states if states[m] == "met"), AP)
    other = next(m for m in states if m != met)
    move = lambda m: "higher" if beside[m]["mean"] > 0 else "lower"
    points = lambda m: (f"{m.split('_')[1]} is {abs(100 * beside[m]['mean']):.1f} points {move(m)} "
                        f"[{number(m, beside[m]['low'], True)}, {number(m, beside[m]['high'], True)}]")
    regions = beside["active_regions"]
    zero = f"For reference, {against_zero('average precision', checks[AP], True)}, and {against_zero('distance', checks[LE], False)}."
    filled = body.format(model=model, n=result["foci"], ap=span(AP, checks[AP]), le=span(LE, checks[LE], " mm"),
                         ap_status=states[AP], le_status=states[LE], met=names[met], other=names[other], other_status=states[other],
                         recall=points("map_recall"), precision=points("map_precision"), zero=zero,
                         regions=f"{abs(regions['mean']):.1f} {'more' if regions['mean'] > 0 else 'fewer'} regions on average")
    return title, states, filled


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|",
                      *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def pick(frame, **where):
    return frame[(frame[list(where)] == pd.Series(where)).all(axis=1)]


SECONDARY = [("auc", "AUC", 3, 1), ("auprc", "AUPRC", 3, 1), ("energy_fraction", "Energy inside the truth, %", 1, 100),
             ("wasserstein_mm", "Wasserstein, mm", 1, 1), ("wasserstein_skill", "Wasserstein skill", 3, 1),
             ("peak_distance_mm", "Peak distance, mm", 2, 1), ("dispersion_mm", "Dispersion, mm", 1, 1)]


def secondary(path):
    """The measures agreed on 17 December, as tables. No margin and no claim."""
    intro = ("## Agreed secondary measures\n\nThese follow the evaluation protocol of 17 December 2026. They carry **no margin and no claim**. "
             "That protocol lists symmetric distance as a secondary result; here it is one of our two tests, because the margins fixed on "
             "23 December use it. Definitions are in `agreed_measures.py`.\n")
    if not path.exists():
        return [intro, "Not computed yet. They come from the saved maps and do not change anything above.\n"]
    data = pd.read_csv(path)

    def cell(r, digits, scale, sign=""):
        f = lambda v: f"{scale * v:{sign}.{digits}f}".replace("-", "−")
        return f"{f(r['mean'])} [{f(r['low'])}, {f(r['high'])}]"

    def block(condition, wanted):
        d = data[(data.condition == condition) & (data.background == "bg15")].set_index(["kind", "measure", "model"])
        get = lambda kind, m, model, digits, scale, sign="": cell(d.loc[(kind, m, model)], digits, scale, sign)
        values = table(["Measure", *(NAMES.get(m, m) for m in MODELS)], [[label, *(get("mean", k, m, n, s) for m in MODELS)] for k, label, n, s in wanted])
        null = table(["Scrambled map (chance)", *(NAMES.get(m, m) for m in MODELS)],
                     [[label, *(get("scrambled", k, m, n, s) for m in MODELS)] for k, label, n, s in wanted])
        gap = table(["ViTESI minus DeepSIF", *VITESI], [[label, *(get("minus DeepSIF", k, m, n, s, "+") for m in VITESI)] for k, label, n, s in wanted])
        share = {k: d.xs(("mean", k), level=("kind", "measure"))["mean"].iloc[0] for k in ("energy_chance_surface", "energy_chance_regions")}
        return values, null, gap, share
    values, null, gap, share = block("single_grown", SECONDARY)
    parts = [intro, "Single spikes, grown patches, 15 dB background, at the largest EEG peak. Brackets are 95% bootstrap intervals over foci.\n", values, "", gap, "", null,
             f"\nChance for energy: the truth covers {100 * share['energy_chance_surface']:.1f}% of the cortical surface and "
             f"{100 * share['energy_chance_regions']:.1f}% of the regions. Wasserstein skill is 1 for a perfect map and 0 for a flat one. "
             "It depends a little on how neighbouring regions are defined (up to .05 on test maps), so differences of a few hundredths should "
             "not be read as real. The atlas does not connect the hemispheres, so we link regions that are each other's nearest on the other side "
             "(39 links). Do not compare our Wasserstein distance or skill with other reports unless they cross between hemispheres the same way.\n",
             "Two spikes at 0 ms, against both patches. Staggered pairs are left out here, because one frame cannot show both spikes.\n"]
    chosen = [s for s in SECONDARY if s[0] in ("auc", "energy_fraction", "wasserstein_skill", "peak_distance_mm", "dispersion_mm")]
    for condition, label, protocol in PAIRS:
        if protocol == "eeg_peak":
            values, _, gap, _ = block(condition, chosen)
            parts += [f"**{label}**\n", values, "", gap, ""]
    return parts


def by_snr(frame, foci_of):
    cell, means, gaps = pick(frame, **MAIN), [], []
    for snr, part in cell.groupby("snr_db"):
        value = per_unit(part, foci_of)
        means += [dict(snr_db=snr, model=m) | g.mean().to_dict() for m, g in value.groupby("model")]
        for metric in (AP, LE, "map_recall", "map_precision"):
            wide = value[metric].unstack("model")
            gaps += [dict(snr_db=snr, model=m, metric=metric) | interval(wide[m] - wide[REFERENCE]) for m in VITESI]
    return pd.DataFrame(means), pd.DataFrame(gaps)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def dots(ax, rows, scale=1):
    """One interval per row, first row on top."""
    for y, (label, color, r) in enumerate(rows):
        ax.plot([r["low"] * scale, r["high"] * scale], [-y, -y], color=color, lw=2, solid_capstyle="round")
        ax.plot(r["mean"] * scale, -y, "o", ms=9, color=color, mec="white", mew=1.5)
    ax.set_yticks([-y for y in range(len(rows))], [r[0] for r in rows], color=INK)
    ax.set_ylim(-len(rows) + 0.4, 0.75)
    ax.axvline(0, color="#c2c2c2", lw=1, zorder=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    style(ax)


def save(fig, path, mark):
    if mark:
        fig.text(0.995, 0.985, mark, ha="right", va="top", fontsize=8, color=MUTED)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def figures(verdict, snr, contrasts, means, out, n, mark):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left", "text.color": INK,
                         "axes.labelcolor": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), layout="constrained")
    for ax, metric, title in ((axes[0], AP, "Average precision"), (axes[1], LE, "Symmetric distance (mm)")):
        rows = [(m, MODELS[m], verdict[m]["checks"][metric]) for m in VITESI]
        dots(ax, rows)
        margin = MARGINS[metric][1]
        ax.axvline(margin, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
        reach = 1.12 * max(abs(margin), *(abs(r[2][k]) for r in rows for k in ("low", "high")))
        ax.set_xlim(-reach, reach)
        ax.text(margin, 0.72, f" margin {number(metric, margin, True)} ", ha="left" if margin < 0 else "right", va="top", fontsize=9, color=MUTED)
        ax.set_title(title)
        ax.set_xlabel("ViTESI minus DeepSIF  (" + ("right" if metric == AP else "left") + " is better for ViTESI)")
    fig.suptitle(f"Is ViTESI close to DeepSIF? Mean and 95% interval over {n} foci", x=0.01, ha="left", fontsize=12)
    save(fig, out / "margins.png", mark)

    fig, axes = plt.subplots(1, 3, figsize=(9, 2.7), layout="constrained", sharex=True, sharey=True)
    for ax, metric, title in zip(axes, ("map_recall", "map_precision", "map_f1"), ("Recall", "Precision", "F1")):
        dots(ax, [(m, MODELS[m], verdict[m]["report_beside"][metric]) for m in VITESI], 100)
        ax.set_title(title)
        ax.set_xlabel("Points, ViTESI minus DeepSIF")
    fig.suptitle(f"What a margin alone would hide. Mean and 95% interval over {n} foci", x=0.01, ha="left", fontsize=12)
    save(fig, out / "recall_gap.png", mark)

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), layout="constrained")
    for ax, metric, title in zip(axes, (AP, LE, "map_recall", "map_precision"), ("Average precision", "Distance (mm)", "Recall (%)", "Precision (%)")):
        for model, color in MODELS.items():
            g = snr[snr.model == model].sort_values("snr_db")
            ax.plot(g.snr_db, g[metric] * (100 if metric in PERCENT else 1), "-o", lw=2, ms=6, color=color, mec="white", mew=1, label=NAMES.get(model, model))
        ax.set_title(title)
        ax.set_xticks([5, 10, 15, 20])
        ax.set_xlabel("Sensor SNR (dB)")
        ax.set_ylim(0, 1 if metric == AP else 100 if metric in PERCENT else None)
        ax.grid(axis="y", color=GRID, lw=0.8)
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Single spikes at each sensor SNR, 15 dB background", x=0.01, ha="left", fontsize=12)
    save(fig, out / "by_snr.png", mark)

    shown = [p for p in PAIRS if p[2] != "event_0.5"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained", sharey=True)
    for ax, metric, title in zip(axes, ("map_recall", "map_precision", "active_regions"), ("Recall (%)", "Precision (%)", "Regions marked")):
        for y, (condition, _, protocol) in enumerate(shown):
            cell = pick(means, **(MAIN | dict(condition=condition, protocol=protocol))).set_index("model")
            for k, (model, color) in enumerate(MODELS.items()):
                ax.plot(cell.loc[model, metric] * (100 if metric in PERCENT else 1), -y + 0.24 - 0.16 * k, "o", ms=8, color=color, mec="white", mew=1,
                        label=NAMES.get(model, model) if y == 0 else None)
        ax.set_yticks([-y for y in range(len(shown))], [p[1] for p in shown], color=INK)
        ax.set_xlim(0, 100 if metric in PERCENT else None)
        ax.set_title(title)
        ax.grid(axis="x", color=GRID, lw=0.8)
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Two spikes, 15 dB background, timed from the EEG only", x=0.01, ha="left", fontsize=12)
    save(fig, out / "pairs.png", mark)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("scores", "cases", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.cases / "manifest.json").read_bytes())
    verdict = json.loads((args.scores / "verdict.json").read_text(encoding="utf-8"))
    means, contrasts = pd.read_csv(args.scores / "means.csv"), pd.read_csv(args.scores / "contrasts.csv")
    raw = pd.read_csv(args.scores / "per_case.csv")
    missing, used = manifest["foci_without_usable_window"], sorted(map(int, manifest["units"]))
    planned = sorted(f for task in json.loads(PLAN.read_text())["tasks"] for f in task)
    mark = "" if sorted(used + missing) == planned else "REHEARSAL on development foci, not an M3 result"
    if verdict["ViTESI 6L"]["foci"] != len(used):
        raise SystemExit(f"Verdict covers {verdict['ViTESI 6L']['foci']} foci, cases have {len(used)}")
    args.out.mkdir(parents=True, exist_ok=False)
    foci_of = {c["sample_id"]: "-".join(map(str, c["foci"])) for c in manifest["cases"]}
    snr, gaps = by_snr(complete(raw), foci_of)
    pairs = sum(len(c["foci"]) == 2 for c in manifest["cases"])
    windows = pd.read_csv(args.cases / "windows.csv")
    usable = int(windows.excluded.isna().sum())
    text = TEXT.read_text(encoding="utf-8")
    parts = [f"# M3 results · {len(used) + len(missing)} foci\n"]
    if mark:
        parts.append(f"**{mark}.**\n")
    parts.append("## Outcome\n")
    rows = []
    for model in VITESI:
        title, states, words = paragraph(model, verdict[model], text)
        claim = "" if model == VITESI[0] or verdict[VITESI[0]]["both_pass"] else \
            "*3L is reported for information only and supports no claim, because 6L had to pass first.*\n\n"
        parts.append(f"### {model}: {title.lower()}\n\n{claim}{words}\n")
        rows += [[f"{model}, {'AP' if m == AP else 'distance mm'}", number(m, c["margin"], True), span(m, c), states[m]] for m, c in verdict[model]["checks"].items()]
    parts += [table(["ViTESI minus DeepSIF", "Margin", "Mean [95% interval]", "Status"], rows), "\n![Margins](margins.png)\n",
              "## Foci, spikes and empty maps\n",
              f"- **Foci with no usable window:** {len(missing)} of {len(used) + len(missing)} ({100 * len(missing) / (len(used) + len(missing)):.1f}%)"
              + (f": {', '.join(map(str, missing))}" if missing else "") + ". Reported and left out, as planned.",
              f"- **Scored:** {len(used)} foci, {len(manifest['windows'])} different spikes, {pairs} pairs that share no focus. {usable} of {len(windows)} clips were usable."]
    empty = raw[(raw.labels == "actual") & (raw.protocol == "eeg_peak")].groupby("model").map_empty.agg(["sum", "size"])
    parts.append("- **Inputs where a model marked nothing** (largest EEG peak, all conditions): "
                 + ", ".join(f"{NAMES.get(m, m)} {int(empty.loc[m, 'sum'])} of {empty.loc[m, 'size']}" for m in MODELS) + ".\n")
    columns = [(AP, "AP"), ("map_precision", "Precision %"), ("map_recall", "Recall %"), ("map_f1", "F1 %"), (LE, "Distance mm"), ("active_regions", "Regions")]
    cells = lambda r: [number(m, r[m]) for m, _ in columns]
    main_means = pick(means, **MAIN).set_index("model")
    parts += ["## Single spikes, grown patches, 15 dB background\n",
              table(["Model", *(c for _, c in columns)], [[NAMES.get(m, m), *cells(main_means.loc[m])] for m in MODELS]),
              f"\nTrue patches average {main_means.target_regions.iloc[0]:.1f} regions.\n", "### The gap that must be stated beside any claim\n",
              table(["ViTESI minus DeepSIF", "Recall, points", "Precision, points", "F1, points", "Regions"],
                    [[m, *(span(k, verdict[m]["report_beside"][k]) for k in ("map_recall", "map_precision", "map_f1", "active_regions"))] for m in VITESI]),
              "\n![Recall gap](recall_gap.png)\n", "### By sensor SNR\n\nDescriptive, no claim.\n",
              table(["SNR, model", *(c for _, c in columns)], [[f"{r.snr_db} dB, {NAMES.get(r.model, r.model)}", *cells(r)]
                    for s in sorted(snr.snr_db.unique()) for m in MODELS for _, r in snr[(snr.snr_db == s) & (snr.model == m)].iterrows()]), "",
              table(["SNR, ViTESI minus DeepSIF", "AP", "Distance mm", "Recall, points", "Precision, points"],
                    [[f"{s} dB, {m}", *(span(k, pick(gaps, snr_db=s, model=m, metric=k).iloc[0]) for k in (AP, LE, "map_recall", "map_precision"))]
                     for s in sorted(gaps.snr_db.unique()) for m in VITESI]), "\n![By SNR](by_snr.png)\n",
              "## Two spikes, 15 dB background\n\nDescriptive, no claim. Staggered pairs are timed from the EEG only; known spike times are shown beside them. "
              "`All EEG peaks` combines maps, so it has no AP.\n"]
    rows, gap_rows = [], []
    for condition, label, protocol in PAIRS:
        where = MAIN | dict(condition=condition, protocol=protocol)
        cell = pick(means, **where).set_index("model")
        rows += [[f"{label}, {RULES[protocol]}, {NAMES.get(m, m)}", *cells(cell.loc[m])] for m in MODELS]
        c = pick(contrasts, **where)
        find = lambda m, k: next((span(k, r) for _, r in pick(c, model=m, metric=k).iterrows()), "–")
        gap_rows += [[f"{label}, {RULES[protocol]}, {m}", *(find(m, k) for k in ("map_recall", "map_precision", LE, "active_regions"))] for m in VITESI]
    parts += [table(["Pair, timing, model", *(c for _, c in columns)], rows), "",
              table(["ViTESI minus DeepSIF", "Recall, points", "Precision, points", "Distance mm", "Regions"], gap_rows), ""]
    found = pick(raw, background="bg15", labels="actual", protocol="eeg_peaks", model=REFERENCE)
    parts += [table(["Pair", "Inputs where the EEG shows only one peak"],
                    [[label, f"{(g.n_maps == 1).sum()} of {len(g)} ({100 * (g.n_maps == 1).mean():.0f}%)"]
                     for c, label in (("pair_50ms", "50 ms"), ("pair_200ms", "200 ms")) for g in [found[found.condition == c]]]),
              "\nWhere only one peak is found, a spike can be missed because of the timing rule and not the model.\n\n![Pairs](pairs.png)\n",
              *secondary(args.scores / "measures_main_summary.csv"),
              "## Limits\n\n" + text.split("## Limits that apply to every outcome\n\n")[1]]
    (args.out / "M3_RESULTS.md").write_text("\n".join(parts), encoding="utf-8")
    snr.round(5).to_csv(args.out / "by_snr.csv", index=False)
    gaps.round(5).to_csv(args.out / "by_snr_contrasts.csv", index=False)
    figures(verdict, snr, contrasts, means, args.out, len(used), mark)
    print("Report written to", args.out, f"({mark})" if mark else "")


if __name__ == "__main__":
    main()
