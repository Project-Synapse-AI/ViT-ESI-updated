"""Score M2-R source pairs event by event while varying only their relative timing.

Run from the worktree root. The untouched arm must reproduce the published M2-R scores exactly.
"""
import argparse
from hashlib import sha256 as hash_bytes
import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import find_peaks
from skimage.filters import threshold_otsu
from threadpoolctl import threadpool_limits
import torch

from model_training.real_data import run_interictal_pilot as prior
from model_training.real_data.ictal_evaluator import MANIFEST, sha256
from model_training.real_data.m2_eval import read_archives
from model_training.real_data.train_nmm import PAD_REGION

# Fixed before scoring. Samples are 2 ms.
BEFORE, AFTER, RAMP = 100, 62, 12
OFFSETS_MS = (0, 50, 100, 200)
ACTIVE_LEVELS = (0.5, 0.1)
PEAK_HEIGHT, PEAK_GAP = 0.5, 25


def isolate(trace):
    """Cut the focal spike out with cosine edges so moving it cannot smear neighbouring activity."""
    peak = int(np.argmax(trace))
    if not BEFORE <= peak < len(trace) - AFTER:
        raise ValueError(f"Spike at sample {peak} is too close to the clip edge")
    kernel = trace[peak - BEFORE:peak + AFTER + 1].astype(np.float32)
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(RAMP) + 0.5) / RAMP)
    kernel[:RAMP] *= ramp
    kernel[-RAMP:] *= ramp[::-1]
    return kernel.astype(np.float32)


def place(kernel, peak):
    if not BEFORE <= peak < 500 - AFTER:
        raise ValueError(f"Spike at sample {peak} would leave the window")
    trace = np.zeros(500, np.float32)
    trace[peak - BEFORE:peak + AFTER + 1] = kernel
    return trace


def otsu(magnitude):
    if magnitude.max() <= magnitude.min():
        return np.empty(0, int)
    return np.flatnonzero(magnitude > threshold_otsu(magnitude, nbins=100))


def score_estimate(estimate, eeg, sources, distances, map_score):
    """Return one row per protocol. Labels choose the time only in the `event` protocol."""
    spread = np.std(eeg, axis=0)
    union = np.unique(np.concatenate([s["patch"] for s in sources]))
    magnitude = np.abs(estimate)
    peak = int(np.argmax(spread))

    def own(active):
        return {f"recall_{s['rank']}": np.intersect1d(active, s["patch"]).size / len(s["patch"]) for s in sources}

    rows = [dict(protocol="eeg_peak", sample=peak, n_maps=1,
                 **map_score(magnitude[:, peak], union, distances), **own(otsu(magnitude[:, peak])))]
    for level in ACTIVE_LEVELS:
        for s in sources:
            t = s["peak"]
            live = [o for o in sources if abs(o["trace"][t]) >= level * np.abs(o["trace"]).max()]
            target = np.unique(np.concatenate([o["patch"] for o in live]))
            active = otsu(magnitude[:, t])
            rows.append(dict(protocol=f"event_{level}", sample=t, n_maps=1, event=s["rank"], n_active=len(live),
                             own_recall=np.intersect1d(active, s["patch"]).size / len(s["patch"]),
                             **map_score(magnitude[:, t], target, distances)))
    # Uses observed EEG only: every well-separated spread peak of at least half the largest.
    padded = np.pad(spread, 1)
    found = find_peaks(padded, height=PEAK_HEIGHT * spread.max(), distance=PEAK_GAP)[0] - 1
    active = np.unique(np.concatenate([otsu(magnitude[:, t]) for t in found]))
    hits = np.intersect1d(active, union).size
    sub = distances[np.ix_(active, union)]
    rows.append(dict(protocol="eeg_peaks", sample=peak, n_maps=len(found), active_regions=active.size,
                     map_precision=hits / active.size, map_recall=hits / union.size,
                     map_symmetric_le_mm=float((sub.min(0).mean() + sub.min(1).mean()) / 2), **own(active)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reference-root", "deepsif-root", "m2r", "out"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or not torch.cuda.is_available():
        parser.error("Needs CUDA and a new --out directory")
    root = args.reference_root.resolve()
    archived = root / "model_training/results"
    published = args.m2r / "attenuation"
    run = json.loads((published / "manifest.json").read_bytes())
    geometry = json.loads((args.m2r / "geometry.json").read_bytes())
    replay = archived / "overnight-2026-12-14/precision-20261220/run.py"
    metadata_path = replay.parent.parent / "nmm/test_sample_source.mat"
    anatomy = root / "anatomy"
    distances_path = args.deepsif_root / "anatomy/dis_matrix_fs_20k.mat"
    atlas_path = anatomy / "fs_cortex_20k_region_mapping.mat"
    gain_path = anatomy / "leadfield_75_20k.mat"
    for path in (replay, metadata_path, distances_path, atlas_path, gain_path, anatomy / "sources_fsav_994.mat"):
        if sha256(path) != run["inputs_sha256"][path.name]:
            raise ValueError(f"Input differs from M2-R: {path}")
    if sha256(args.m2r / "geometry.json") != run["geometry_sha256"]:
        raise ValueError("Geometry differs from M2-R")
    spec = importlib.util.spec_from_file_location("archived_precision_scorer", replay)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    distances = loadmat(distances_path)["raw_dis_matrix"]
    gain = prior.load_leadfield_mat(gain_path).astype(np.float64)
    coords = loadmat(anatomy / "sources_fsav_994.mat")["positions"]
    metadata = loadmat(metadata_path, variable_names=["selected_region", "scale_ratio"])
    label_rows = [c["archived_patch_row"] for c in run["clips"]]
    masks = metadata["selected_region"][label_rows].copy()
    for i, clip in enumerate(run["clips"]):
        masks[i, 0] = PAD_REGION
        masks[i, 0, :len(clip["patch"])] = clip["patch"]

    foci = []
    with TemporaryDirectory(prefix="m2r-timing-") as temporary, threadpool_limits(1):
        _, files, _ = read_archives([Path(a["path"]) for a in run["archives"]],
                                    run["inputs_sha256"][gain_path.name], Path(temporary))
        dataset = prior.ForegroundSpikes(
            [dict(row=i, center=c["center"], clip=c["member"], path=files[c["digest"]]) for i, c in enumerate(run["clips"])],
            {"selected_region": masks, "scale_ratio": metadata["scale_ratio"][label_rows]}, gain, coords)
        sigma = 0.8493 * geometry["half_mm"]
        for i, clip in enumerate(run["clips"]):
            _, source, patch = dataset.load_source(i)
            trace = source[patch[0]].copy()
            if int(np.argmax(trace)) != clip["spike"] - clip["start"]:
                raise ValueError("Clip peak differs from the recorded spike time")
            weights = np.exp(-distances[patch[0], patch] ** 2 / (2 * sigma ** 2)).astype(np.float32)
            topography = gain[:, patch] @ weights
            foci.append(dict(patch=patch, trace=trace, kernel=isolate(trace), topography=topography,
                             native=clip["spike"] - clip["start"],
                             scalp=float(np.std(topography) * trace.max())))

    def build(arm, ids, peaks, traces):
        order = sorted(ids, key=lambda i: -foci[i]["scalp"])
        sources = [dict(patch=foci[i]["patch"], trace=t, peak=p, rank="strong" if i == order[0] else "weak")
                   for i, p, t in zip(ids, peaks, traces)]
        clean = sum(foci[i]["topography"][:, None] * t[None, :] for i, t in zip(ids, traces)).astype(np.float32)
        gap = abs(peaks[0] - peaks[-1]) * 2
        return dict(arm=arm, offset_ms=gap, sources=sources, clean=clean)

    checkpoints = {}
    for depth in (3, 6):
        found = list((archived / f"ablation/a4/depth{depth}-workers4-s0/download/out/training").rglob("VIT_model.pt"))
        if len(found) != 1:
            raise ValueError(f"Expected one exported A4 depth {depth} checkpoint")
        checkpoints[depth] = found[0]
    torch.set_float32_matmul_precision("highest")
    vit3, vit6 = (prior.load_vitesi(depth, checkpoints[depth]) for depth in (3, 6))
    deepsif = prior.load_published_deepsif(args.deepsif_root, json.loads(MANIFEST.read_text()), sha256(atlas_path))
    operator = prior.sloreta_operator(gain)
    prior.verify_sloreta(gain, operator)

    records = []
    with torch.inference_mode(), threadpool_limits(1):
        for case in run["cases"]:
            ids = case["clip_indices"]
            native = [foci[i]["native"] for i in ids]
            trials = [build("original", ids, native, [foci[i]["trace"] for i in ids])]
            for amplitude in ("native", "balanced"):
                if len(ids) == 1 and amplitude == "balanced":
                    continue
                target = max(foci[i]["scalp"] for i in ids)
                kernels = [foci[i]["kernel"] * np.float32(1 if amplitude == "native" else target / foci[i]["scalp"])
                           for i in ids]
                layouts = [("native", native)]
                if len(ids) == 2:
                    # Keep the native order and centre both spikes on the native midpoint.
                    middle = round(sum(native) / 2)
                    for ms in OFFSETS_MS:
                        first = middle - ms // 4
                        peaks = [first, first + ms // 2]
                        layouts.append((str(ms), peaks if native[0] <= native[1] else peaks[::-1]))
                for name, peaks in layouts:
                    trials.append(build(f"{amplitude}_{name}", ids, peaks, [place(k, p) for k, p in zip(kernels, peaks)]))
            noise = np.random.RandomState(case["noise_seed"]).standard_normal((75, 500)).astype(np.float32)
            for trial in trials:
                for snr in prior.SNR_LEVELS:
                    eeg, _ = prior.paired_eeg(trial["clean"], noise, snr)
                    signal = torch.from_numpy(eeg[None]).cuda()
                    estimates = {
                        "ViTESI 6L": vit6(signal)[0].cpu().numpy(),
                        "ViTESI 3L": vit3(signal)[0].cpu().numpy(),
                        "Original DeepSIF": deepsif(signal.transpose(1, 2).contiguous())["last"][0].T.cpu().numpy(),
                        "sLORETA": (operator @ eeg).astype(np.float32),
                    }
                    digest = hash_bytes(eeg.tobytes()).hexdigest()
                    for model, estimate in estimates.items():
                        for row in score_estimate(estimate, eeg, trial["sources"], distances, scorer.map_score):
                            records.append(dict(sample_id=case["sample_id"], n_sources=len(ids), arm=trial["arm"],
                                                offset_ms=trial["offset_ms"], snr_db=snr, model=model,
                                                eeg_sha256=digest, **row))
            print("Scored", case["sample_id"], len(trials), "arms", flush=True)
    frame = pd.DataFrame(records)

    # Parity: untouched clips under the published protocol must equal the M2-R table.
    key = ["sample_id", "snr_db", "model"]
    old = pd.read_csv(published / "per_case.csv").query("labels == 'actual'").set_index(key).sort_index()
    new = frame.query("arm == 'original' and protocol == 'eeg_peak'").set_index(key).sort_index()
    if not old.index.equals(new.index) or not (old.eeg_sha256 == new.eeg_sha256).all():
        raise ValueError("Untouched EEG differs from M2-R")
    for column in ("auprc", "map_precision", "map_recall", "map_symmetric_le_mm", "active_regions"):
        np.testing.assert_allclose(old[column], new[column], rtol=1e-6, err_msg=column)
    args.out.mkdir(parents=True)
    frame.to_csv(args.out / "per_case.csv", index=False)
    (args.out / "manifest.json").write_text(json.dumps(dict(
        runner_sha256=sha256(Path(__file__)),
        runner_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        m2r_manifest_sha256=sha256(published / "manifest.json"), m2r_geometry_sha256=run["geometry_sha256"],
        checkpoint_sha256=run["checkpoint_sha256"], cuda_device=torch.cuda.get_device_name(),
        kernel_samples=dict(before=BEFORE, after=AFTER, ramp=RAMP), offsets_ms=OFFSETS_MS,
        active_levels=ACTIVE_LEVELS, eeg_peaks=dict(height=PEAK_HEIGHT, gap_samples=PEAK_GAP),
        foci=[dict(center=c["center"], native_peak=f["native"], scalp_amplitude=f["scalp"],
                   patch_size=len(f["patch"])) for c, f in zip(run["clips"], foci)],
        parity="untouched arm reproduces M2-R attenuation", rows=len(frame),
        unique_eeg=int(frame.eeg_sha256.nunique()),
    ), indent=2) + "\n", encoding="utf-8")
    print("Parity verified", len(frame), "rows", frame.eeg_sha256.nunique(), "EEGs")


if __name__ == "__main__":
    main()
