"""Prepare the M3 test cases from verified archives. Runs no model and computes no metric.

    python -m model_training.real_data.m3_inputs prepare --verified DEST/verified.json --dest DEST --growth DIR --scales FILE --work DIR
    python -m model_training.real_data.m3_inputs freeze  --plan m3_foci.json --deepsif-root ... --work DIR --cache NEW --cases NEW

`prepare` handles each verified task once, so it can run as tasks arrive. `freeze` needs every planned focus, then draws
the pairs, rebuilds and checks every EEG input and writes the case files. Cases follow the 12-foci benchmark with two
planned differences: new seed, and one round of pairs so that no two pairs share a focus.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap
import pandas as pd
from scipy.io import loadmat

from model_training.real_data.ictal_evaluator import sha256
from model_training.real_data.nmm_benchmark import (AFTER, BACKGROUND_DB, BEFORE, CONDITIONS, MAX_REPLICATES, ROOT, SNR_DB,
                                                    Benchmark, adjacency_matrix, check, draw_rounds, scan, valid_patches)

SEED, ROUNDS = 20261227, 1
HALF_MM = 48  # Fixed by M2-R. DeepSIF's growing script redraws it on every run, so later draws are ignored.


def choose(center, windows, options, scale, seed=SEED, rounds=ROUNDS):
    """Up to six usable windows and one patch per replicate, drawn as in the 12-foci benchmark."""
    rng = np.random.default_rng([seed, center])
    usable = windows[(windows.center == center) & (windows.excluded == "")].sort_values(["condition", "start"])
    digests = [str(d) for d in rng.permutation(usable.digest.to_numpy())[:MAX_REPLICATES]]
    if not digests:
        return None
    n = max(rounds, len(digests))
    picks = rng.choice(len(options), n, replace=len(options) < n)
    peak = usable.set_index("digest").peak
    return dict(scale=float(scale), windows=digests, peaks=[int(peak[d]) for d in digests],
                candidates=[int(options[i][0]) for i in picks], patches=[options[i][1] for i in picks])


def draw_cases(units, distances, seed=SEED, rounds=ROUNDS):
    rng = np.random.default_rng(seed)
    cases = [dict(sample_id=f"s{c}r{r}", foci=[c], replicate=r, windows=[units[c]["windows"][r]], peak=units[c]["peaks"][r])
             for c in sorted(units) for r in range(len(units[c]["windows"]))]
    for r, matching in enumerate(draw_rounds(units, rng, rounds)):
        for pair in matching:
            a, b = pair
            cases.append(dict(sample_id=f"p{a}-{b}r{r}", foci=pair, replicate=r,
                              windows=[units[c]["windows"][r % len(units[c]["windows"])] for c in pair],
                              middle=int(rng.integers(BEFORE + 50, 500 - AFTER - 50)),
                              separation_mm=float(distances[np.ix_(units[a]["patches"][r], units[b]["patches"][r])].min())))
    for i, case in enumerate(cases):
        case["noise_seed"] = int(np.random.SeedSequence([seed, i]).generate_state(1)[0])
    return cases


def growth(folders):
    """Published DeepSIF patch candidates per focus."""
    pool = {}
    for path in sorted(Path(folders).rglob("candidates.mat")):
        rows = loadmat(path)["selected_region_all"]
        for center in range(994):
            if rows[center, 0].size:
                if center in pool:
                    raise ValueError(f"Focus {center} was grown twice")
                pool[center] = rows[center, 0]
    return pool


def scales(path):
    """First archived DeepSIF scale per focus, the M2-R rule. Only pairs at native amplitude depend on it."""
    m = loadmat(path, variable_names=["selected_region", "scale_ratio"])
    centers = m["selected_region"][:, 0, 0].astype(int)
    return {c: float(m["scale_ratio"][np.flatnonzero(centers == c)[0], 0, 0]) for c in set(centers.tolist())}


def prepare_archive(job):
    archive, digest, gain_hash, pool, scale, folder, seed, rounds = job
    if (folder / "units.json").exists():
        return folder
    if sha256(archive) != digest:
        raise ValueError(f"Archive changed since verification: {archive}")
    rows, banks = scan((archive, gain_hash))
    windows = pd.DataFrame(rows)
    adjacency = adjacency_matrix()
    region_of = loadmat(ROOT / "anatomy/fs_cortex_20k_region_mapping.mat")["rm"].ravel()
    cortex = loadmat(ROOT / "anatomy/fs_cortex_20k.mat")
    hemispheres = [set(region_of[cortex[k].ravel().astype(int) - 1]) for k in ("left_ind", "right_ind")]
    units = {}
    for center in sorted(json.loads((archive.parent / "summary.json").read_text())["records"], key=lambda r: r["region"]):
        center = center["region"]
        options = valid_patches({(center, 0): pool[center]}, center, adjacency, hemispheres)
        units[center] = choose(center, windows, options, scale[center], seed, rounds) if len(windows) else None
    used = sorted({d for u in units.values() if u for d in u["windows"]})
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "banks.npy", np.stack([banks[d] for d in used]) if used else np.empty((0, 500, 994), np.float32))
    windows.to_csv(folder / "windows.csv", index=False)
    partial = folder / "units.tmp"
    partial.write_text(json.dumps(dict(archive_sha256=digest, windows=used, units=units)), encoding="utf-8")
    os.replace(partial, folder / "units.json")
    return folder


def prepare(archives, pool, scale, work, seed=SEED, rounds=ROUNDS, workers=2):
    """`archives` maps each verified archive path to its hash. Two workers keep memory low."""
    gain_hash = sha256(ROOT / "anatomy/leadfield_75_20k.mat")
    jobs = [(p, d, gain_hash, pool, scale, work / d[:16], seed, rounds) for p, d in archives.items()]
    with ProcessPoolExecutor(workers) as executor:
        return list(executor.map(prepare_archive, jobs))


def freeze(work, foci, deepsif_root, cache, out, seed=SEED, rounds=ROUNDS, provenance=None):
    parts = [(p.parent, json.loads(p.read_text())) for p in sorted(work.glob("*/units.json"))]
    got = [int(c) for _, part in parts for c in part["units"]]
    if sorted(got) != sorted(foci):
        raise ValueError(f"Prepared foci differ from the plan: {len(set(foci) - set(got))} missing, {len(set(got) - set(foci))} extra")
    units = {int(c): u for _, part in parts for c, u in part["units"].items() if u}
    where = {d: (folder / "banks.npy", i) for folder, part in parts for i, d in enumerate(part["windows"])}
    distances_path = Path(deepsif_root) / "anatomy/dis_matrix_fs_20k.mat"
    cases = draw_cases(units, loadmat(distances_path)["raw_dis_matrix"], seed, rounds)
    used = sorted({d for c in cases for d in c["windows"]})
    cache.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=False)
    bank = open_memmap(cache / "windows.npy", "w+", np.float32, (len(used), 500, 994))
    for i, d in enumerate(used):
        bank[i] = np.load(where[d][0], mmap_mode="r")[where[d][1]]
    bank.flush()
    del bank
    inputs = (ROOT / "anatomy/leadfield_75_20k.mat", distances_path, ROOT / "anatomy/fs_cortex_20k_region_mapping.mat")
    manifest = dict(seed=seed, half_mm=HALF_MM, conditions=CONDITIONS, background_db=BACKGROUND_DB, snr_db=SNR_DB,
                    kernel=dict(before=BEFORE, after=AFTER), foci_without_usable_window=sorted(set(foci) - set(units)),
                    archives_sha256=sorted(part["archive_sha256"] for _, part in parts), provenance=provenance or {},
                    inputs_sha256={p.name: sha256(p) for p in inputs}, windows=used,
                    window_cache_sha256=sha256(cache / "windows.npy"),
                    units={str(c): units[c] for c in sorted(units)}, cases=cases)
    (out / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    pd.concat([pd.read_csv(folder / "windows.csv") for folder, _ in parts]).sort_values(["center", "condition", "start"]).to_csv(
        out / "windows.csv", index=False)
    keys = Benchmark(deepsif_root, cache, out / "manifest.json").pairs_of()
    with ProcessPoolExecutor(4) as executor:
        rows = [r for part in executor.map(check, [(deepsif_root, cache, keys[i::16], out / "manifest.json") for i in range(16)]) for r in part]
    frame = pd.DataFrame(rows).sort_values(["sample_id", "condition", "background", "snr_db"]).reset_index(drop=True)
    if len(frame) != len(keys) * len(BACKGROUND_DB) * len(SNR_DB) or not frame.eeg_sha256.is_unique:
        raise ValueError("Missing or repeated EEG inputs")
    frame.round(4).to_csv(out / "eeg_inputs.csv", index=False)
    print(len(units), "foci with a usable window,", len(cases), "cases,", len(frame), "distinct EEG inputs, all checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("prepare", "freeze"))
    for name in ("verified", "dest", "growth", "scales", "work", "plan", "deepsif-root", "cache", "cases"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.step == "prepare":
        verified = json.loads(args.verified.read_text())
        archives = {args.dest / a["run"] / f"task-{int(t):03d}/results.tar.gz": a["sha256"] for t, a in verified["archives"].items()}
        done = prepare(archives, growth(args.growth), scales(args.scales), args.work)
        units = [u for f in done for u in json.loads((f / "units.json").read_text())["units"].values()]
        print(len(done), "archives prepared,", len(units), "foci,", sum(len(u["windows"]) for u in units if u), "windows chosen")
    else:
        verified = json.loads(args.verified.read_text())
        if not verified["complete"] or verified["plan_sha256"] != sha256(args.plan):
            raise SystemExit("Every planned task must be verified first")
        foci = [f for t in json.loads(args.plan.read_text())["tasks"] for f in t]
        prepared = {json.loads(p.read_text())["archive_sha256"] for p in args.work.glob("*/units.json")}
        if prepared != {a["sha256"] for a in verified["archives"].values()}:
            raise SystemExit("Prepared archives differ from the verified ones")
        freeze(args.work, foci, args.deepsif_root, args.cache, args.cases, provenance=dict(
            plan_sha256=verified["plan_sha256"], scales_sha256=sha256(args.scales),
            growth_sha256={p.parent.name: sha256(p) for p in sorted(args.growth.rglob("candidates.mat"))}))


if __name__ == "__main__":
    main()
