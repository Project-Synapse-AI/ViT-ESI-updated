"""Add the agreed secondary measures to finished M3 scores, from the maps the scorer saved. Loads no model.

    python -m model_training.real_data.m3_measures SCORES_DIR CASES_DIR --deepsif-root ... [--cells main|all] [--minutes N]

`main` covers the cells in the report (15 dB background) and `all` every input. Finished chunks are kept, so the same
command continues after an interruption, and `all` reuses what `main` computed. Definitions are in agreed_measures.py.

The truths are built once in the main process. Workers get plain arrays, so they do not load PyTorch (about 2 GB each).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

from model_training.real_data.agreed_measures import Transport, bootstrap, quick_measures, region_graph, surface_share
from model_training.real_data.ictal_evaluator import sha256

KEYS = ["sample_id", "condition", "background", "snr_db", "model"]
SCRAMBLE_SEED = 20261222  # The scorer's shuffled-label permutation, so both nulls match.
WORKERS = 8
MEASURES = ["auc", "auprc", "energy_fraction", "wasserstein_mm", "wasserstein_skill", "peak_distance_mm", "dispersion_mm"]
_state = {}


def prepare(manifest, distances_path):
    """Everything the workers need, as plain arrays."""
    from model_training.real_data.nmm_benchmark import ROOT, adjacency_matrix, shrink  # loads PyTorch

    distances, adjacency = loadmat(distances_path)["raw_dis_matrix"], adjacency_matrix()
    cortex = loadmat(ROOT / "anatomy/fs_cortex_20k.mat")
    region_of = loadmat(ROOT / "anatomy/fs_cortex_20k_region_mapping.mat")["rm"].ravel().astype(int)
    truths = {}
    for case in manifest["cases"]:
        for condition, rule in manifest["conditions"].items():
            if rule["n"] == len(case["foci"]):
                truths[case["sample_id"], condition] = truth_of(manifest, case, rule, lambda patch: shrink(patch, adjacency, distances))
    return dict(truths=truths, distances=distances, graph=region_graph(adjacency, distances),
                share=surface_share(cortex["pos"], cortex["tri"].astype(int) - int(cortex["tri"].min()), region_of - region_of.min()))


def truth_of(manifest, case, rule, shrink):
    """Union of the patches, built from the manifest exactly as Benchmark.case does."""
    patches = [manifest["units"][str(center)]["patches"][case["replicate"]] for center in case["foci"]]
    return np.unique(np.concatenate([shrink(p) if rule["size"] == "ten" else p for p in patches]))


def start_worker(shared):
    _state.update(shared, move=Transport(shared["graph"]), flat={}, order=np.random.RandomState(SCRAMBLE_SEED).permutation(994))


def measure_chunk(job):
    maps_path, background, out, deadline = job
    if out.exists():
        return out
    if deadline and time.time() > deadline:
        return None
    s = _state
    saved = np.load(maps_path)
    rows = []
    with threadpool_limits(1):
        for x, owner in zip(saved["maps"], saved["owners"]):
            if owner[2] != background:
                continue
            truth = s["truths"][owner[0], owner[1]]
            key = tuple(truth)
            if key not in s["flat"]:
                s["flat"][key] = s["move"](np.ones(994), truth)
            for null, values in ((0, x), (1, x[s["order"]])):
                cost = s["move"](values, truth)
                rows.append(dict(zip(KEYS, owner)) | dict(scrambled=null, wasserstein_mm=cost, wasserstein_flat_mm=s["flat"][key],
                                                         wasserstein_skill=1 - cost / s["flat"][key])
                            | quick_measures(values, truth, s["distances"], s["share"]))
    partial = out.with_suffix(".tmp")
    pd.DataFrame(rows).astype(dict(snr_db=int)).to_pickle(partial)
    partial.rename(out)
    return out


def summarise(frame, foci_of):
    """SNRs, then windows, then one value per focus or pair. Bootstrap over those units."""
    out = []
    for (condition, background), cell in frame.groupby(["condition", "background"]):
        case = cell.groupby(["sample_id", "model", "scrambled"])[[*MEASURES, "energy_chance_surface", "energy_chance_regions"]].mean().reset_index()
        unit = case.assign(unit=case.sample_id.map(foci_of)).groupby(["scrambled", "unit", "model"]).mean(numeric_only=True)
        real, null = unit.loc[0], unit.loc[1]
        tag = dict(condition=condition, background=background)
        for measure in MEASURES:
            wide, scrambled = real[measure].unstack("model"), null[measure].unstack("model")
            for model in wide:
                out.append(tag | dict(measure=measure, model=model, kind="mean") | bootstrap(wide[model]))
                out.append(tag | dict(measure=measure, model=model, kind="scrambled") | bootstrap(scrambled[model]))
                out.append(tag | dict(measure=measure, model=model, kind="minus scrambled") | bootstrap(wide[model] - scrambled[model]))
                if model.startswith("ViTESI"):
                    out.append(tag | dict(measure=measure, model=model, kind="minus DeepSIF") | bootstrap(wide[model] - wide["Original DeepSIF"]))
        for chance in ("energy_chance_surface", "energy_chance_regions"):
            out.append(tag | dict(measure=chance, model="", kind="mean") | bootstrap(real[chance].unstack("model").iloc[:, 0]))
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scores", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--deepsif-root", type=Path, required=True)
    parser.add_argument("--cells", choices=("main", "all"), default="main")
    parser.add_argument("--minutes", type=float, help="Start no new chunk after this long, then exit with code 3")
    args = parser.parse_args()
    started, deadline = time.time(), time.time() + 60 * args.minutes if args.minutes else None
    record = json.loads((args.scores / "manifest.json").read_text(encoding="utf-8"))
    parts = args.scores.parent / record["parts_folder"]
    distances_path = args.deepsif_root / "anatomy/dis_matrix_fs_20k.mat"
    manifest = json.loads((args.cases / "manifest.json").read_bytes())
    if sha256(distances_path) != manifest["inputs_sha256"][distances_path.name] or \
            sha256(args.cases / "manifest.json") != record["sha256"]["manifest.json"]:
        raise SystemExit("These cases or distances are not the ones that were scored")
    for name, digest in record["maps"].items():
        if sha256(parts / name) != digest:
            raise SystemExit(f"Saved maps changed since scoring: {name}")
    code = "".join(sha256(Path(__file__).with_name(n)) for n in ("agreed_measures.py", "m3_measures.py"))
    folder = args.scores / f"measures-parts-{code[:6]}{code[64:70]}"
    folder.mkdir(exist_ok=True)
    backgrounds = ["bg15"] if args.cells == "main" else list(manifest["background_db"])
    jobs = [(parts / name, b, folder / f"{name.split('.')[0]}-{b}.pkl", deadline) for b in backgrounds for name in record["maps"]]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # for the workers: they use one thread, and buffers for 16 cost 1 GB each
    with ProcessPoolExecutor(WORKERS, initializer=start_worker, initargs=(prepare(manifest, distances_path),)) as pool:
        done = list(pool.map(measure_chunk, jobs))
    if None in done:
        print(f"Time is up with {sum(d is not None for d in done)} of {len(jobs)} chunks finished. Run the same command again.")
        raise SystemExit(3)
    frame = pd.concat([pd.read_pickle(d) for d in done], ignore_index=True)
    scored = pd.read_csv(args.scores / "per_case.csv")
    scored = scored[(scored.protocol == "eeg_peak") & scored.background.isin(backgrounds)].assign(scrambled=lambda f: (f.labels == "shuffled").astype(int))
    joined = frame.merge(scored[[*KEYS, "scrambled", "auc", "auprc", "energy_fraction", "map_peak_distance_mm"]], on=[*KEYS, "scrambled"],
                         suffixes=("", "_scorer"), validate="one_to_one")
    if not len(joined) == len(frame) == len(scored):
        raise SystemExit("Measures and scores do not cover the same inputs")
    # The committed scorer already gives these two, so they check the saved maps and truths.
    np.testing.assert_allclose(joined.energy_fraction, joined.energy_fraction_scorer, rtol=1e-9)
    real = joined.scrambled == 0
    np.testing.assert_allclose(joined.peak_distance_mm[real], joined.map_peak_distance_mm[real], rtol=1e-9)
    joined.drop(columns=["energy_fraction_scorer", "map_peak_distance_mm"]).to_csv(args.scores / f"measures_{args.cells}.csv", index=False)
    foci_of = {c["sample_id"]: "-".join(map(str, c["foci"])) for c in manifest["cases"]}
    summarise(joined, foci_of).round(5).to_csv(args.scores / f"measures_{args.cells}_summary.csv", index=False)
    print(len(frame), "maps measured, energy fraction and peak distance equal the scorer's,", round(time.time() - started), "s")


if __name__ == "__main__":
    main()
