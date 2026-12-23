"""Evaluate fresh TVB NMM foreground clips with the archived frozen models and map scorer."""
import argparse
from dataclasses import dataclass
from hashlib import sha256 as hash_bytes
import importlib.util
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.io import loadmat
from threadpoolctl import threadpool_limits
import torch

from model_training.real_data import run_interictal_pilot as prior
from model_training.real_data.ictal_evaluator import MANIFEST, sha256
from model_training.real_data.train_nmm import PAD_REGION


@dataclass(frozen=True)
class Clip:
    archive: str
    center: int
    seed: int
    condition: int
    start: int
    spike: int
    member: str
    digest: str


def read_archives(paths, gain_hash, scratch):
    clips, provenance = [], []
    seen_digests, seen_windows, seen_archives = set(), set(), set()
    files = {}
    for digest, path in sorted((sha256(path), path) for path in paths):
        if ((path.parent / "results.sha256").read_text().split()[0].lower() != digest
                or (path.parent / "exit-code.txt").read_text().strip() != "0"
                or digest in seen_archives):
            raise ValueError(f"Expected a distinct verified successful archive: {path}")
        seen_archives.add(digest)
        with tarfile.open(path, "r:gz") as tar:
            members = {}
            for member in tar:
                name = PurePosixPath(member.name)
                if member.isfile():
                    if name.is_absolute() or ".." in name.parts or name in members:
                        raise ValueError(f"Unsafe or duplicate archive member {name}")
                    members[name] = member
            summary = json.load(tar.extractfile(members[PurePosixPath("summary.json")]))
            provenance.append({"path": str(path.resolve()), "sha256": digest,
                               "summary": summary,
                               "environment": json.load(tar.extractfile(members[PurePosixPath("environment.json")]))})
            for record in summary["records"]:
                center = record["region"]
                root = PurePosixPath(f"a{center}")
                region = json.load(tar.extractfile(members[root / "manifest.json"]))
                if (region != record or not 0 <= center < 994 or region["sampling_rate_hz"] != 500
                        or region["leadfield_sha256"] != gain_hash):
                    raise ValueError(f"Inconsistent generation provenance for {root} in {path}")
                provenance[-1].setdefault("excluded_boundary_spikes", [])
                for entry in region["clips"]:
                    member = root / entry["path"]
                    payload = tar.extractfile(members[member]).read()
                    clip = Clip(digest, center, region["seed"], entry["condition"],
                                entry["window_start_1based"], entry["spike_time_1based"],
                                member.as_posix(), entry["sha256"])
                    if (hash_bytes(payload).hexdigest() != clip.digest or clip.start < 1
                            or (clip.start - 1) % 500):
                        raise ValueError(f"Invalid clip hash or window: {member}")
                    # Inherited MATLAB floor(t/500) puts exact boundary peaks outside the clip.
                    if clip.spike == clip.start - 1 and clip.spike > 0:
                        provenance[-1]["excluded_boundary_spikes"].append(vars(clip))
                        continue
                    if not clip.start <= clip.spike < clip.start + 500:
                        raise ValueError(f"Unexpected spike outside clip: {member}")
                    window = (center, clip.seed, clip.condition, clip.start)
                    if window in seen_windows or clip.digest in seen_digests:
                        continue
                    seen_windows.add(window)
                    seen_digests.add(clip.digest)
                    destination = scratch / f"{clip.digest}.mat"
                    destination.write_bytes(payload)
                    files[clip.digest] = destination
                    clips.append(clip)
    return sorted(clips, key=lambda x: (x.center, x.seed, x.condition, x.start, x.archive)), files, provenance


def choose_clips(clips, smoke):
    by_focus = {}
    for clip in clips:
        by_focus.setdefault(clip.center, []).append(clip)
    if smoke and clips:
        return clips[:1]
    if len(clips) < 12 or len(by_focus) < 6:
        raise ValueError(f"M2 needs 12 nonoverlapping clips across at least 6 foci; found "
                         f"{len(clips)} across {len(by_focus)}")
    # Round-robin across foci before drawing another clip from any focus.
    return [group[index] for index in range(max(map(len, by_focus.values())))
            for group in by_focus.values() if index < len(group)][:12]


def choose_pairs(patches, distances):
    separation = {(i, j): float(distances[np.ix_(patches[i], patches[j])].min())
                  for i, j in combinations(range(len(patches)), 2)}

    def match(remaining):
        if not remaining:
            return []
        i, *others = remaining
        for j in sorted(others, key=lambda j: (-separation[i, j], j)):
            if separation[i, j] > 0:
                tail = match([k for k in others if k != j])
                if tail is not None:
                    return [(i, j)] + tail
        return None

    pairs = match(list(range(len(patches))))
    if pairs is None:
        raise ValueError("Selected clips cannot form six pairs with mutually disjoint patches within each pair")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reference-root", "deepsif-root", "out"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--m1-smoke", action="store_true", help="Evaluate one verified M1 single only")
    parser.add_argument("--geometry", type=Path, help="Verified M2-R masks from m2r_geometry.py")
    parser.add_argument("--baseline", type=Path, help="M2 manifest to lock clips and pairs")
    parser.add_argument("--published-decay", action="store_true")
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    if bool(args.geometry) != bool(args.baseline) or (args.published_decay and not args.geometry):
        parser.error("M2-R requires both --geometry and --baseline")
    if args.geometry and args.m1_smoke:
        parser.error("M2-R needs all M2 clips")
    if args.m1_smoke and (len(args.archives) != 1 or args.archives[0].parent.parent.name != "nmm-m1-20261222-a"):
        parser.error("--m1-smoke requires the verified nmm-m1-20261222-a archive")
    if args.out.exists():
        parser.error("--out must be a new directory")
    root = args.reference_root.resolve()
    archived = root / "model_training/results"
    replay = archived / "overnight-2026-12-14/precision-20261220/run.py"
    archived_manifest = archived / "interictal-nmm-2026-12-14/brainforge-local-score/manifest.json"
    expected = json.loads(archived_manifest.read_text())
    metadata_path = replay.parent.parent / "nmm/test_sample_source.mat"
    gain_path = root / "anatomy/leadfield_75_20k.mat"
    atlas_path = root / "anatomy/fs_cortex_20k_region_mapping.mat"
    coords_path = root / "anatomy/sources_fsav_994.mat"
    distances_path = args.deepsif_root / "anatomy/dis_matrix_fs_20k.mat"
    input_hashes = {p.name: sha256(p) for p in (metadata_path, gain_path, atlas_path, distances_path, coords_path, replay)}
    if input_hashes[replay.name] != "819e2b4d17664717686a2642a5a2faf779361b560a208aef5e32a6b56710af61":
        raise ValueError("Archived map scorer hash differs")
    for name, digest in input_hashes.items():
        if name in expected["inputs_sha256"] and expected["inputs_sha256"][name] != digest:
            raise ValueError(f"Archived input hash differs: {name}")
    spec = importlib.util.spec_from_file_location("archived_precision_scorer", replay)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    distances = loadmat(distances_path)["raw_dis_matrix"]
    gain = prior.load_leadfield_mat(gain_path).astype(np.float64)
    coords = loadmat(coords_path)["positions"]
    metadata = loadmat(metadata_path, variable_names=["selected_region", "scale_ratio"])
    labels = metadata["selected_region"]
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen evaluation requires CUDA")
    torch.set_float32_matmul_precision("highest")
    with TemporaryDirectory(prefix="m2-eval-") as temporary:
        available, paths, source_archives = read_archives(args.archives, input_hashes[gain_path.name], Path(temporary))
        clips = choose_clips(available, args.m1_smoke)
        label_rows = []
        for clip in clips:
            matches = np.flatnonzero(labels[:, 0, 0] == clip.center)
            if not len(matches):
                raise ValueError(f"No archived 10-region patch for focus {clip.center}")
            label_rows.append(int(matches[0]))
        masks = labels[label_rows].copy()
        patch_rule = "First archived test row per center supplies both 10-region patch and positive peak scale; paired amplitude ratios can favor one focus"
        if args.geometry:
            geometry = json.loads(args.geometry.read_bytes())
            baseline = json.loads(args.baseline.read_bytes())
            if (len(geometry["patches"]) != 12 or len(baseline["clips"]) != 12
                    or input_hashes != baseline["inputs_sha256"]):
                raise ValueError("M2 run inputs differ")
            for i, (c, old, new) in enumerate(zip(clips, baseline["clips"], geometry["patches"])):
                if (c.digest != old["digest"] or c.center != new["center"] or c.center != new["patch"][0]
                        or label_rows[i] != old["archived_patch_row"]):
                    raise ValueError("M2 source identity differs")
                masks[i,0] = PAD_REGION
                masks[i,0,:len(new["patch"])] = new["patch"]
            patch_rule = "DeepSIF growth, frozen M2 focal scales, " + (
                f"DeepSIF Gaussian half-distance {geometry['half_mm']} mm" if args.published_decay
                else "M2 relative distance attenuation")
        dataset = prior.ForegroundSpikes(
            [dict(row=i, center=c.center, clip=c.member, path=paths[c.digest]) for i, c in enumerate(clips)],
            {"selected_region": masks, "scale_ratio": metadata["scale_ratio"][label_rows]}, gain, coords,
        )
        with threadpool_limits(1):
            singles = [dataset.load_source(i) for i in range(len(clips))]
            if args.published_decay:
                # The loader leaves the first region (the focus) at full scaled amplitude.
                for i, (_, source, patch) in enumerate(singles):
                    sigma = 0.8493 * geometry["half_mm"]
                    weights = np.exp(-distances[patch[0],patch]**2 / (2*sigma**2)).astype(np.float32)
                    if not np.isclose(weights[0], 1) or not np.isfinite(weights).all():
                        raise ValueError("Invalid attenuation")
                    trace = source[patch[0]].copy()
                    source[patch] = weights[:,None] * trace[None,:]
                    clean = (dataset.gain[:,patch] @ weights)[:,None] * trace[None,:]
                    singles[i] = clean, source, patch
    patches = [patch for _, _, patch in singles]
    if not args.geometry and any(len(set(patch)) != 10 or PAD_REGION in patch for patch in patches):
        raise ValueError("Expected 10 distinct regions per archived patch")
    cases = [(i,) for i in range(len(clips))]
    if args.geometry:
        cases = [tuple(c["clip_indices"]) for c in baseline["cases"]]
        for ids in cases:
            if len(ids) == 2 and np.intersect1d(patches[ids[0]], patches[ids[1]]).size:
                raise ValueError("M2 pair overlaps under new masks")
    elif not args.m1_smoke:
        cases += choose_pairs(patches, distances)
    checkpoints = {}
    for depth in (3, 6):
        files = list((archived / f"ablation/a4/depth{depth}-workers4-s0/download/out/training").rglob("VIT_model.pt"))
        if len(files) != 1:
            raise ValueError(f"Expected one exported A4 depth {depth} checkpoint")
        checkpoints[depth] = files[0]
    vit3, vit6 = (prior.load_vitesi(depth, checkpoints[depth]) for depth in (3, 6))
    deepsif = prior.load_published_deepsif(args.deepsif_root, json.loads(MANIFEST.read_text()), input_hashes[atlas_path.name])
    operator = prior.sloreta_operator(gain)
    verification = prior.verify_sloreta(gain, operator)
    permutation = np.random.RandomState(20261222).permutation(994)
    records, case_manifest = [], []
    with torch.inference_mode(), threadpool_limits(1):
        for ids in cases:
            clean = sum(singles[i][0] for i in ids).astype(np.float32)
            truth = np.unique(np.concatenate([patches[i] for i in ids]))
            seed = ids[0] if len(ids) == 1 else int(np.random.SeedSequence(ids).generate_state(1)[0])
            noise = np.random.RandomState(seed).standard_normal(clean.shape).astype(np.float32)
            case_id = "|".join(map(str, ids))
            case_manifest.append(dict(sample_id=case_id, clip_indices=ids, noise_seed=seed,
                                      true_regions=truth.tolist(), shuffled_regions=sorted(permutation[truth].tolist())))
            for snr in prior.SNR_LEVELS:
                eeg, measured = prior.paired_eeg(clean, noise, snr)
                peak = int(np.argmax(np.std(eeg, axis=0)))
                signal = torch.from_numpy(eeg[None]).cuda()
                estimates = {
                    "ViTESI 6L": vit6(signal)[0].cpu().numpy(),
                    "ViTESI 3L": vit3(signal)[0].cpu().numpy(),
                    "Original DeepSIF": deepsif(signal.transpose(1, 2).contiguous())["last"][0].T.cpu().numpy(),
                    "sLORETA": (operator @ eeg).astype(np.float32),
                }
                for model, estimate in estimates.items():
                    if estimate.shape != (994, 500) or not np.isfinite(estimate).all():
                        raise ValueError(f"{model} invalid estimate with shape {estimate.shape}")
                    for control, target in (("actual", truth), ("shuffled", permutation[truth])):
                        records.append(dict(sample_id=case_id, model=model, n_sources=len(ids), labels=control,
                                            snr_db=snr, realized_snr_db=measured, peak_sample=peak, peak_ms=2 * peak,
                                            eeg_sha256=hash_bytes(eeg.tobytes()).hexdigest(),
                                            **scorer.map_score(np.abs(estimate[:, peak]), target, distances)))
            print(f"Scored {case_id} at all four SNRs", flush=True)
    frame = pd.DataFrame(records)
    if len(frame) != len(cases) * 32 or frame.eeg_sha256.nunique() != len(cases) * 4:
        raise ValueError("Unexpected record count or duplicate EEG input")
    metrics = list(records[0])[list(records[0]).index("auprc"):]
    summary = frame.groupby(["n_sources", "snr_db", "model", "labels"]).agg(
        n=("sample_id", "size"), **{metric: (metric, "mean") for metric in metrics},
        n_defined_precision=("map_precision", "count"),
        n_defined_symmetric_le=("map_symmetric_le_mm", "count"),
    ).reset_index()
    if args.geometry:
        if [(c["sample_id"], c["noise_seed"]) for c in case_manifest] != [
                (c["sample_id"], c["noise_seed"]) for c in baseline["cases"]]:
            raise ValueError("M2 pairing or noise seed changed")
    args.out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(args.out / "per_case.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    manifest = dict(
        mode="M2-R" if args.geometry else ("M1 single smoke" if args.m1_smoke else "M2 fresh frozen evaluation"),
        runner_sha256=sha256(Path(__file__)), archived_manifest_sha256=sha256(archived_manifest),
        runner_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True).strip(),
        inputs_sha256=input_hashes, archives=source_archives, torch_version=torch.__version__,
        cuda_runtime=torch.version.cuda, cuda_device=torch.cuda.get_device_name(),
        checkpoint_sha256=expected["checkpoint_sha256"], sloreta_verification=verification,
        clips=[dict(**vars(clip), archived_patch_row=row, patch=patch.tolist(),
                    archived_positive_peak_scale=float(metadata["scale_ratio"][row, 0, 0]))
               for clip, row, patch in zip(clips, label_rows, patches)],
        cases=case_manifest, snr_db=prior.SNR_LEVELS, shuffled_seed=20261222,
        patch_rule=patch_rule, geometry_sha256=sha256(args.geometry) if args.geometry else None,
        baseline_sha256=sha256(args.baseline) if args.baseline else None,
        eligible_windows=len(available), n_scores=len(frame), unique_eeg_inputs=frame.eeg_sha256.nunique(),
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
