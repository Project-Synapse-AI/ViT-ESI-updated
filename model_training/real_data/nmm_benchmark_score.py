"""Score the 12-foci NMM benchmark, or M3, with the frozen #44 protocol. Writes per-case rows only.

    python -m model_training.real_data.nmm_benchmark_score --reference-root ... --deepsif-root ... --m2r ...
        --cache ... --out NEW_DIR [--cases DIR] [--minutes N] [--smoke]

Finished chunks are kept, so rerunning the same command after an interruption continues where it stopped.
The map each model gives at the EEG peak is saved beside its chunk, so `m3_measures` can add measures without the models.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256 as hash_bytes
import json
import multiprocessing
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from model_training.real_data import run_interictal_pilot as prior
from model_training.real_data.common_peak import observed_peak
from model_training.real_data.ictal_evaluator import MANIFEST, sha256
from model_training.real_data.nmm_benchmark import BACKGROUND_DB, CONDITIONS, HERE, ROOT, SNR_DB, Benchmark, m2r_singles
from model_training.real_data.shared_protocol import Source, average_events, score_case

KEYS = ["sample_id", "condition", "background", "snr_db", "model", "labels"]
SHUFFLE_SEED = 20261222  # Same permutation as M2 and M2-R.
WORKERS, CHUNK = 4, 8  # Eight workers crashed on the 6 GB GPU laptop.
_state = {}


class Models:
    def __init__(self, reference_root, deepsif_root, gain):
        archived = reference_root / "model_training/results/ablation/a4"
        self.vit = {}
        for depth in (6, 3):
            found = list((archived / f"depth{depth}-workers4-s0/download/out/training").rglob("VIT_model.pt"))
            if len(found) != 1:
                raise ValueError(f"Expected one exported A4 depth {depth} checkpoint")
            self.vit[f"ViTESI {depth}L"] = prior.load_vitesi(depth, found[0])  # checks the weight hash
        self.deepsif = prior.load_published_deepsif(deepsif_root, json.loads(MANIFEST.read_text()),
                                                   sha256(ROOT / "anatomy/fs_cortex_20k_region_mapping.mat"))
        self.operator = prior.sloreta_operator(gain)

    def __call__(self, eeg):
        signal = torch.from_numpy(eeg[None]).cuda()
        out = {name: model(signal)[0].cpu().numpy() for name, model in self.vit.items()}
        out["Original DeepSIF"] = self.deepsif(signal.transpose(1, 2).contiguous())["last"][0].T.cpu().numpy()
        out["sLORETA"] = (self.operator @ eeg).astype(np.float32)
        for name, estimate in out.items():
            if estimate.shape != (994, 500) or not np.isfinite(estimate).all():
                raise ValueError(f"{name}: invalid estimate {estimate.shape}")
        return out


def checked_inputs(b, frozen, sample_id, condition):
    """Rebuild one case's EEG inputs and require the committed hashes.

    Call this outside `threadpool_limits(1)`. The cases were frozen with the default BLAS threads, and one thread rounds
    the background differently (one value of one M3 input, by 9e-10).
    """
    case, inputs = b.case(sample_id, condition), []
    for background in BACKGROUND_DB:
        for snr in SNR_DB:
            eeg = b.eeg(case, background, snr)
            if hash_bytes(eeg.tobytes()).hexdigest() != frozen[sample_id, condition, background, snr]:
                raise ValueError(f"EEG differs from the committed hash: {sample_id}, {condition}, {background}, {snr} dB")
            inputs.append((background, snr, eeg))
    return case, inputs


def frozen_hashes(cases):
    return pd.read_csv(cases / "eeg_inputs.csv").set_index(["sample_id", "condition", "background", "snr_db"]).eeg_sha256


def score_chunk(job):
    """Score a few cases and save them, so a crash loses at most one chunk per worker."""
    args, keys, path = job
    if path.exists():
        return path
    if args.deadline and time.time() > args.deadline:
        return None
    torch.set_float32_matmul_precision("highest")
    if not _state:
        b = Benchmark(args.deepsif_root, args.cache, args.cases / "manifest.json")
        _state.update(b=b, models=Models(args.reference_root, args.deepsif_root, b.gain))
    b, models = _state["b"], _state["models"]
    frozen = frozen_hashes(args.cases)
    permutation = np.random.RandomState(SHUFFLE_SEED).permutation(994)
    records, maps, owners = [], [], []
    for sample_id, condition in keys:
        case, inputs = checked_inputs(b, frozen, sample_id, condition)
        sources = {
            "actual": [Source(s["rank"], s["patch"], s["trace"], s["peak"]) for s in case["sources"]],
            "shuffled": [Source(s["rank"], permutation[s["patch"]], s["trace"], s["peak"]) for s in case["sources"]]}
        with torch.inference_mode(), threadpool_limits(1):
            for background, snr, eeg in inputs:
                peak = observed_peak(eeg)
                for model, estimate in models(eeg).items():
                    maps.append(np.abs(estimate[:, peak]).astype(np.float32))
                    owners.append((sample_id, condition, background, snr, model))
                    for labels, target in sources.items():
                        for row in score_case(estimate, eeg, target, b.distances):
                            records.append(dict(zip(KEYS, (sample_id, condition, background, snr, model, labels))) | row)
    np.savez(path.with_suffix(".maps.npz"), maps=np.stack(maps), owners=np.array(owners, dtype=str))  # before the chunk counts as done
    partial = path.with_suffix(".tmp")
    pd.DataFrame(records).to_pickle(partial)
    partial.rename(path)
    return path


def check_against_m2r(args):
    """Models plus shared scorer must reproduce the published M2-R single-spike scores."""
    torch.set_float32_matmul_precision("highest")
    b = Benchmark(args.deepsif_root, args.cache)
    models = Models(args.reference_root, args.deepsif_root, b.gain)
    old = pd.read_csv(args.m2r.parent / "m2r-followup-20261223/timing/per_case.csv", dtype={"sample_id": str})
    old = old[(old.arm == "native_native") & (old.protocol == "eeg_peak")].set_index(["sample_id", "snr_db", "model"])
    columns = ["auprc", "map_precision", "map_recall", "map_symmetric_le_mm", "active_regions"]
    n = 0
    with torch.inference_mode(), threadpool_limits(1):
        for i, snr, eeg, s, peak, trace in m2r_singles(args, b):
            for model, estimate in models(eeg).items():
                row = score_case(estimate, eeg, [Source("strong", s["patch"], trace, peak)], b.distances)[0]
                np.testing.assert_allclose([row[c] for c in columns],
                                           old.loc[(str(i), snr, model), columns].to_numpy(float), rtol=1e-6)
                n += 1
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("reference-root", "deepsif-root", "m2r", "cache", "out"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Two cases per condition, plus the M2-R replay")
    parser.add_argument("--cases", type=Path, default=HERE, help="Folder with manifest.json and eeg_inputs.csv")
    parser.add_argument("--minutes", type=float, help="Start no new chunk after this long, then exit with code 3")
    args = parser.parse_args()
    args.deadline = time.time() + 60 * args.minutes if args.minutes else None
    if args.smoke and args.cases != HERE:
        parser.error("--smoke replays the 12-foci benchmark only")
    if args.out.exists() or not torch.cuda.is_available():
        parser.error("Needs CUDA and a new --out directory")
    keys = Benchmark(args.deepsif_root, args.cache, args.cases / "manifest.json").pairs_of()
    if args.smoke:
        keys = [k for c in CONDITIONS for k in [x for x in keys if x[1] == c][:2]]
    started = time.monotonic()
    code = [Path(__file__), *(Path(__file__).with_name(n) for n in ("nmm_benchmark.py", "shared_protocol.py", "common_peak.py"))]
    stamp = hash_bytes("".join(sha256(p) for p in [*code, args.cases / "manifest.json", args.cases / "eeg_inputs.csv"]).encode()).hexdigest()
    # Chunks are only reused by the same code and inputs.
    parts = args.out.with_name(f"{args.out.name}-parts-{stamp[:12]}")
    parts.mkdir(parents=True, exist_ok=True)
    jobs = [(args, keys[i::-(-len(keys) // CHUNK)], parts / f"{i:03d}.pkl") for i in range(-(-len(keys) // CHUNK))]
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
        replay = pool.submit(check_against_m2r, args) if args.smoke else None
        done = []
        for path in pool.map(score_chunk, jobs):
            done.append(path)
            print(f"{len(done)}/{len(jobs)} chunks, {time.monotonic() - started:.0f} s", flush=True)
        if replay:
            print("Published M2-R single-spike scores reproduced:", replay.result(), "of 192")
    if None in done:
        print(f"Time is up with {sum(p is not None for p in done)} of {len(jobs)} chunks finished. Run the same command again.")
        raise SystemExit(3)
    # A case never spans two chunks, so averaging per chunk gives the same rows with little memory.
    cases, n_rows, empty = [], 0, []
    for path in done:
        frame = pd.read_pickle(path)
        cases.append(average_events(frame, KEYS))
        n_rows += len(frame)
        actual = frame[frame.labels == "actual"]
        empty.append(actual.groupby(["protocol", "model"]).map_empty.sum())
    cases = pd.concat(cases, ignore_index=True)
    expected = len(keys) * len(BACKGROUND_DB) * len(SNR_DB) * 4 * 2
    if (cases.groupby("protocol").size() != expected).any() or cases.protocol.nunique() != 4:
        raise ValueError("Unexpected number of scored cases")
    args.out.mkdir(parents=True)
    cases.to_csv(args.out / "per_case.csv", index=False)
    here = Path(__file__).resolve().parent
    (args.out / "manifest.json").write_text(json.dumps(dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dirty=subprocess.check_output(["git", "status", "--porcelain", "-uno"], text=True).splitlines(),
        sha256={p.name: sha256(p) for p in (Path(__file__), here / "nmm_benchmark.py", here / "shared_protocol.py",
                                          here / "common_peak.py", args.cases / "manifest.json", args.cases / "eeg_inputs.csv")},
        parts_folder=parts.name, parts={p.name: sha256(p) for p in done},
        maps={(m := p.with_suffix(".maps.npz")).name: sha256(m) for p in done},
        vitesi_sha256=prior.VITESI_HASHES, deepsif_sha256=prior.PUBLISHED_WEIGHTS_SHA256,
        torch=torch.__version__, device=torch.cuda.get_device_name(), smoke=args.smoke,
        eeg_inputs=len(keys) * 12, rows=n_rows), indent=2) + "\n", encoding="utf-8")
    print(len(keys) * 12, "EEG inputs,", n_rows, "rows,", round(time.monotonic() - started), "s")
    print("Empty maps", pd.concat(empty).groupby(level=[0, 1]).sum().unstack().to_string())


if __name__ == "__main__":
    main()
