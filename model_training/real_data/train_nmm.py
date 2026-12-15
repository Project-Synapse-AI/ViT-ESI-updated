"""Train a compact ViTESI on a traceable development split of NMM clips."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from scipy.io import loadmat
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import DataLoader, Dataset

from model_training.models.vit import EEGViTpl
from model_training.utils.utl import CosineSimilarityLoss

ROOT = Path(__file__).resolve().parents[2]
SNR_LEVELS = (5, 10, 15, 20)
PAD_REGION = 15213
SEED = 20261214


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paired_rows(metadata, library, clip_manifest=None):
    """Retain the actual clip IDs named by the metadata, one row per waveform."""
    labels = metadata["selected_region"]
    clips = metadata["random_samples"]
    if labels.ndim != 3 or labels.shape[:2] != clips.shape or labels.shape[1] != 1:
        raise ValueError("Expected the published single-source NMM metadata")
    staged = {}
    if clip_manifest:
        staged = {name: Path(path) for _, name, path in json.loads(clip_manifest.read_text())}
    groups = {}
    seen = set()
    for row, (center, clip) in enumerate(zip(labels[:, 0, 0], clips[:, 0], strict=True)):
        if not (0 <= center < 994 and center == int(center) and int(clip) > 0):
            raise ValueError(f"Invalid center or clip ID in row {row}")
        center, clip = int(center), int(clip)
        name = f"nmm_spikes/a{center}/nmm_{clip}.mat"
        if name in seen:
            continue
        seen.add(name)
        path = staged.get(name) if clip_manifest else library / name
        if path is not None and path.is_file():
            groups.setdefault(center, []).append({"row": row, "center": center, "clip": name, "path": str(path)})
    if len(groups) < 8:
        raise ValueError(f"Need at least eight represented cortical centers, found {len(groups)}")
    return groups


def balanced_rows(groups, centers, count, rng):
    # Rotate across region groups so large archives at individual centers do not dominate the smoke.
    per_center = [iter(rng.permutation(len(groups[c]))) for c in centers]
    result = []
    while len(result) < count:
        previous = len(result)
        for center, order in zip(centers, per_center, strict=True):
            i = next(order, None)
            if i is not None:
                result.append(groups[center][int(i)])
            if len(result) == count:
                return result
        if len(result) == previous:
            raise ValueError(f"Requested {count} distinct clips and found {len(result)}")
    return result


def development_split(groups, n_train, n_val):
    rng = np.random.default_rng(SEED)
    centers = rng.permutation(sorted(groups)).tolist()
    # Each set owns entire centers because the Kaggle metadata lacks verified run lineage.
    # A center holdout also makes this development metric sensitive to spatial transfer.
    n_heldout = max(2, len(centers) // 4)
    val_centers, train_centers = centers[:n_heldout], centers[n_heldout:]
    train = balanced_rows(groups, train_centers, n_train, rng)
    val = balanced_rows(groups, val_centers, n_val, rng)
    if ({r["clip"] for r in train} & {r["clip"] for r in val}
            or {r["center"] for r in train} & {r["center"] for r in val}):
        raise ValueError("Development partitions overlap")
    return train, val


class ForegroundSpikes(Dataset):
    """Project a labelled foreground patch and add measured white sensor noise."""

    def __init__(self, rows, metadata, gain, coords, validation=False):
        self.rows = rows
        self.labels = metadata["selected_region"]
        self.scales = metadata["scale_ratio"]
        self.gain = gain
        self.coords = coords
        self.validation = validation

    def __len__(self):
        return len(self.rows)

    def load_source(self, index):
        entry = self.rows[index]
        row, center = entry["row"], entry["center"]
        regions = self.labels[row, 0]
        regions = regions[regions != PAD_REGION]
        if not len(regions) or regions[0] != center or np.any((regions < 0) | (regions >= 994) | (regions != np.floor(regions))):
            raise ValueError(f"Invalid cortical labels for metadata row {row}")
        regions = regions.astype(np.int64)
        bank = loadmat(entry["path"], variable_names=["data"])["data"]
        if bank.shape != (500, 994):
            raise ValueError(f"Expected a 500 by 994 spike clip, got {bank.shape} in {entry['clip']}")
        waveform = np.asarray(bank[:, center], dtype=np.float32)
        scale = self.scales[row, 0, 0]
        if not np.isfinite(waveform).all() or waveform.max() <= 0 or not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid foreground waveform or scale for metadata row {row}")
        waveform = waveform * np.float32(scale / waveform.max())
        distance = np.linalg.norm(self.coords[regions] - self.coords[center], axis=1)
        decay = np.ones_like(distance) if distance.max() == 0 else np.exp(-np.log(2) * (distance / distance.max()) ** 2)
        decay = decay.astype(np.float32)
        source = np.zeros((994, 500), dtype=np.float32)
        source[regions] = decay[:, None] * waveform[None, :]
        clean = (self.gain[:, regions] @ decay)[:, None] * waveform[None, :]
        return clean, source, regions

    def __getitem__(self, index):
        clean, source, _ = self.load_source(index)
        row = self.rows[index]["row"]
        rng = np.random.default_rng(np.random.SeedSequence([SEED, row])) if self.validation else np.random
        snr_db = SNR_LEVELS[index % len(SNR_LEVELS)] if self.validation else int(rng.choice(SNR_LEVELS))
        noise = rng.standard_normal(clean.shape).astype(np.float32)
        clean_norm = np.linalg.norm(clean)
        if not np.isfinite(clean_norm) or clean_norm <= 0:
            raise ValueError(f"Invalid sensor projection for metadata row {row}")
        noisy = clean + noise * np.float32(clean_norm / (np.linalg.norm(noise) * 10 ** (snr_db / 20)))
        maximum = np.abs(noisy).max()
        return torch.from_numpy(noisy / maximum), torch.from_numpy(source / maximum)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", required=True, type=Path)
    p.add_argument("--library", type=Path)
    p.add_argument("--clip-manifest", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--train-count", type=int, required=True)
    p.add_argument("--validation-count", type=int, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    if bool(args.library) == bool(args.clip_manifest):
        p.error("Use exactly one of --library and --clip-manifest")
    if not torch.cuda.is_available():
        p.error("Training smoke requires CUDA")
    if min(args.train_count, args.validation_count, args.epochs, args.batch_size) < 1 or args.workers < 0:
        p.error("Counts and epochs must be positive and workers non-negative")
    pl.seed_everything(SEED, workers=True)
    torch.set_float32_matmul_precision("highest")
    meta = loadmat(args.metadata)
    fwd_path = ROOT / "anatomy/leadfield_75_20k.mat"
    atlas_path = ROOT / "anatomy/sources_fsav_994.mat"
    gain = loadmat(fwd_path)["fwd"].astype(np.float32)
    coords = loadmat(atlas_path)["positions"]
    if gain.shape != (75, 994) or coords.shape != (994, 3):
        raise ValueError("Unexpected leadfield or atlas shape")
    train, val = development_split(paired_rows(meta, args.library, args.clip_manifest), args.train_count, args.validation_count)
    datasets = (ForegroundSpikes(train, meta, gain, coords),
                ForegroundSpikes(val, meta, gain, coords, validation=True))
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "seed": SEED, "snr_db": SNR_LEVELS, "train": train, "validation": val,
        "dataset": "Kaggle foreground-only NMM, single-source metadata",
        "archive_sample_rate_hz": None,
        "archive_timebase": "unverified; public clips store samples without a time vector",
        "split": "center-disjoint development split; simulation lineage unavailable",
        "target": "signed foreground with inherited spatial decay; EEG and target share the same noisy EEG scale",
        "metadata_sha256": digest(args.metadata), "leadfield_sha256": digest(fwd_path), "atlas_sha256": digest(atlas_path),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "workers": args.workers, "batch_size": args.batch_size,
    }
    manifest = args.out / "manifest.json"
    manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"prepared {len(train)} train / {len(val)} validation clips", flush=True)
    options = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": True}
    if args.workers:
        options.update(prefetch_factor=1, persistent_workers=True)
    loaders = [DataLoader(ds, shuffle=(i == 0), **options) for i, ds in enumerate(datasets)]
    model = EEGViTpl(75, 994, depth=3, criterion=CosineSimilarityLoss())
    best = ModelCheckpoint(dirpath=args.out / "checkpoints", monitor="validation_loss", save_last=True)
    trainer = pl.Trainer(accelerator="gpu", devices=1, precision="32-true", max_epochs=args.epochs,
                         callbacks=[best, EarlyStopping(monitor="validation_loss", patience=20, check_finite=True)],
                         default_root_dir=args.out, log_every_n_steps=5, enable_progress_bar=False)
    with threadpool_limits(1):
        for ds in datasets:
            x, y = ds[0]
            if x.shape != (75, 500) or y.shape != (994, 500) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError("Invalid smoke tensors")
        trainer.fit(model, *loaders)
    weights = torch.load(best.best_model_path, map_location="cpu", weights_only=True)["state_dict"]
    export = args.out / "VIT_model.pt"
    torch.save(weights, export)
    report.update(epochs_completed=trainer.current_epoch, validation_loss=float(best.best_model_score),
                  checkpoint_sha256=digest(export), parameters=sum(p.numel() for p in model.parameters()))
    manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"passed CUDA training and validation; {report['epochs_completed']} epochs", flush=True)


if __name__ == "__main__":
    main()
