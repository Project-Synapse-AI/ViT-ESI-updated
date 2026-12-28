"""Continue training a finished ViTESI on NMM cases, or on its own SEREEGA cases as the control.

    python -m model_training.real_data.finetune_nmm --arm nmm|sereega --library DIR --start VIT_model.pt --start-sha256 HASH
        --depth 6 --seed 0 --out NEW_DIR [--sereega-folder .../simu/train8k_s0] [--flips]

Both arms use the same starting weights, learning rate, number of steps and NMM validation cases. Only the training cases
differ. Loads weights only: the optimiser starts fresh. No test focus can be loaded, see `nmm_training`.
"""
import argparse
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from model_training.models.vit import EEGViTpl
from model_training.real_data.ictal_evaluator import sha256
from model_training.real_data.nmm_training import ROOT, SEED, Epochs, Library, TrainingCases, ValidationCases
from model_training.utils.utl import CosineSimilarityLoss

SEREEGA_SPLIT = "3007b8bdae66ca001d9cc4176c2205aad5a868379c53ca95b5602ee47a5a0b12"  # the 6,000 training cases of A4


def one_thread(_):
    """Workers with one maths thread each. Otherwise they compete for the CPU and loading takes much longer."""
    threadpool_limits(1)
    torch.set_num_threads(1)


class SereegaCases(Dataset):
    """The 6,000 cases the starting weights were trained on, with their 5 dB noise. The 2,000 held-out cases stay out.

    Case `k` is always the same for one seed, as in `TrainingCases`, and each case is used once per 6,000.
    """

    def __init__(self, folder, seed, flips=False):
        sys.path.insert(0, str(ROOT / "model_training"))  # loaders.py imports its neighbours by bare name
        from loaders import EsiDatasetds_new

        folder = Path(folder).resolve()
        self.data = EsiDatasetds_new(str(folder.parents[4]), str(folder / f"{folder.name}fsav_994_config.json"), folder.name, "fsav_994",
                                     "standard_1020", 8000, 5, noise_type={"white": 1.0, "pink": 0.0}, norm="linear")
        self.data.md_dict = {}  # never read, and copying it to each Windows worker took 90 s
        if len(self.data) != 8000:
            raise ValueError(f"Expected the 8,000 cases of train8k_s0, found {len(self.data)}")
        self.indices = random_split(range(8000), [6000, 2000], generator=torch.Generator().manual_seed(0))[0].indices
        if hash_bytes(json.dumps(self.indices).encode()).hexdigest() != SEREEGA_SPLIT:
            raise ValueError("The split differs from the one the starting weights were trained on")
        self.seed, self.flips = seed, flips

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        block, place = divmod(k, len(self.indices))
        order = np.random.default_rng([SEED, self.seed, 0, block]).permutation(len(self.indices))
        np.random.seed(np.random.SeedSequence([SEED, self.seed, 1, k]).generate_state(4))  # the loader draws its noise from here
        eeg, source = self.data[self.indices[order[place]]]
        sign = -1 if self.flips and np.random.default_rng([SEED, self.seed, 2, k]).random() < 0.5 else 1
        return sign * eeg.float(), sign * source.float()


class FineTune(EEGViTpl):
    """Also records the size of the whole gradient, because the failed 6L run with flips showed it first there."""

    def on_train_epoch_start(self):
        self.norms = []

    def on_before_optimizer_step(self, optimizer):
        self.norms.append(torch.nn.utils.get_total_norm([p.grad for p in self.parameters() if p.grad is not None]).detach())


class Record(pl.Callback):
    def __init__(self, path):
        self.path, self.started = path, time.time()

    def write(self, trainer, model, epoch, **more):
        row = dict(epoch=epoch, seconds=round(time.time() - self.started),
                   **{k: float(v) for k, v in trainer.callback_metrics.items()}, **more)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(row, flush=True)

    def on_validation_end(self, trainer, model):
        if trainer.state.fn == "validate":
            self.write(trainer, model, 0)

    def on_train_epoch_end(self, trainer, model):
        norms = torch.stack(model.norms).cpu().numpy()
        if not np.isfinite(norms).all():
            raise RuntimeError("STOP: a gradient is not finite")
        self.write(trainer, model, trainer.current_epoch + 1, gradient_median=float(np.median(norms)), gradient_largest=float(norms.max()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=("nmm", "sereega"), required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--sereega-folder", type=Path)
    p.add_argument("--start", type=Path, required=True)
    p.add_argument("--start-sha256", required=True)
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--flips", action="store_true")
    p.add_argument("--learning-rate", type=float, required=True, choices=(1e-4, 3e-4), help="the two values the plan allows")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--cases", type=int, default=6000, help="training cases per epoch")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true", help="use 48 validation cases")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("HARD STOP: CUDA is required")
    if (args.arm == "sereega") != bool(args.sereega_folder):
        p.error("the sereega arm, and only that one, needs --sereega-folder")
    if sha256(args.start) != args.start_sha256:
        raise SystemExit("The starting weights are not the ones in the plan")
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("highest")
    train_library, val_library = Library(args.library, "train"), Library(args.library, "validation")
    if set(train_library.foci) & set(val_library.foci):
        raise SystemExit("Training and validation share a focus")
    validation = ValidationCases(val_library, args.flips)
    if args.smoke:
        validation = Subset(validation, np.linspace(0, len(validation) - 1, 48).astype(int).tolist())
    cases = (TrainingCases(train_library, args.seed, args.cases, args.flips) if args.arm == "nmm"
             else SereegaCases(args.sereega_folder, args.seed, args.flips))

    def loader(data, workers, sampler=None):
        more = dict(num_workers=workers, persistent_workers=True, prefetch_factor=2, worker_init_fn=one_thread) if workers else {}
        return DataLoader(data, batch_size=args.batch_size, sampler=sampler, pin_memory=True, **more)

    train, val = loader(cases, args.workers, Epochs(args.cases)), loader(validation, min(args.workers, 2))
    model = FineTune(75, 994, depth=args.depth, lr=args.learning_rate, criterion=CosineSimilarityLoss())
    weights = torch.load(args.start, map_location="cpu", weights_only=True)
    weights = weights.get("state_dict", weights)
    if not next(iter(weights)).startswith("model."):
        weights = {"model." + k: v for k, v in weights.items()}
    model.load_state_dict(weights, strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    report = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()} | dict(
        commit=commit, code_sha256={n: sha256(Path(__file__).with_name(n)) for n in ("finetune_nmm.py", "nmm_training.py", "nmm_benchmark.py")},
        library={f.parent.name: json.loads(f.read_text())["banks_sha256"] for f in sorted(args.library.glob("task-*/index.json"))},
        train_foci=train_library.foci, validation_foci=val_library.foci, gpu=torch.cuda.get_device_name())
    (args.out / "manifest.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    best = ModelCheckpoint(dirpath=args.out / "checkpoints", monitor="validation_loss", save_last=True)
    trainer = pl.Trainer(accelerator="gpu", devices=1, precision="32-true", max_epochs=args.epochs, logger=False,
                         callbacks=[best, Record(args.out / "progress.jsonl")], enable_progress_bar=False)
    with threadpool_limits(1):
        trainer.validate(model, val, verbose=False)  # the starting weights, as epoch 0
        trainer.fit(model, train, val)
    torch.save(torch.load(best.best_model_path, map_location="cpu", weights_only=True)["state_dict"], args.out / "VIT_model.pt")
    report |= dict(best_validation_loss=float(best.best_model_score), best_checkpoint=Path(best.best_model_path).name,
                   checkpoint_sha256=sha256(args.out / "VIT_model.pt"), epochs_completed=trainer.current_epoch)
    (args.out / "manifest.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("finished", report["best_checkpoint"], report["checkpoint_sha256"], flush=True)


if __name__ == "__main__":
    main()
