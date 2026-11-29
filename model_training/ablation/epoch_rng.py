"""Opt-in RNG checkpoint state for the single-GPU persistent SEREEGA loaders."""

from dataclasses import dataclass
import hashlib
import random

from lightning_fabric.utilities.seed import pl_worker_init_function
import numpy as np
import torch
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from torch.utils.data import default_collate, get_worker_info


class LatestEpochCheckpoint(ModelCheckpoint):
    """Keep last.ckpt current even when the validation score does not improve."""

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        if self.save_last and self._last_global_step_saved != trainer.global_step:
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))


@dataclass
class WorkerStream:
    """Share each worker's MT19937 state and optional cumulative batch fingerprints."""

    state: torch.Tensor
    fingerprints: torch.Tensor
    audit: bool
    restoring: bool = False

    @classmethod
    def create(cls, workers, audit):
        return cls(torch.zeros((workers, 627), dtype=torch.int64).share_memory_(),
                   torch.zeros((workers, 32), dtype=torch.uint8).share_memory_(), audit)

    def init(self, worker_id):
        pl_worker_init_function(worker_id, rank=0)
        if self.restoring:
            saved = self.state[worker_id].numpy()
            np.random.set_state(("MT19937", saved[:624].astype(np.uint32),
                                 int(saved[624]), int(saved[625]), saved[626:].view(np.float64)[0]))

    def collate(self, samples):
        batch = default_collate(samples)
        worker_id = get_worker_info().id
        row = self.state[worker_id].numpy()
        _, keys, index, has_gaussian, gaussian = np.random.get_state()
        row[:624] = keys
        row[624:626] = (index, has_gaussian)
        row[626] = np.float64(gaussian).view(np.int64)
        if self.audit:
            digest = self.fingerprints[worker_id].numpy()
            chain = hashlib.sha256(digest.tobytes())
            for tensor in batch:
                chain.update(tensor.contiguous().numpy())
            digest[:] = np.frombuffer(chain.digest(), dtype=np.uint8)
        return batch


class EpochRng(Callback):
    """Checkpoint parent and worker RNG states after a completed epoch."""

    def __init__(self, train_loader, val_loader, train_stream, val_stream):
        self.loaders = (train_loader, val_loader)
        self.streams = (train_stream, val_stream)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        _, keys, index, has_gaussian, gaussian = np.random.get_state()
        checkpoint["epoch_rng"] = {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
            "python": random.getstate(),
            "numpy": (torch.tensor(keys.astype(np.int64)), index, has_gaussian, gaussian),
            "workers": [stream.state.clone() for stream in self.streams],
            "batch_fingerprints": [stream.fingerprints.clone() for stream in self.streams],
            "audit": self.streams[0].audit,
        }

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        saved = checkpoint.get("epoch_rng")
        if saved is None or saved["audit"] != self.streams[0].audit:
            raise ValueError("Resume requires a compatible checkpoint with worker RNG state")
        torch.set_rng_state(saved["torch"].cpu())
        torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda"]])
        random.setstate(saved["python"])
        keys, index, has_gaussian, gaussian = saved["numpy"]
        np.random.set_state(("MT19937", keys.cpu().numpy().astype(np.uint32),
                             index, has_gaussian, gaussian))
        for loader, stream, state, fingerprints in zip(
            self.loaders, self.streams, saved["workers"], saved["batch_fingerprints"], strict=True,
        ):
            stream.state.copy_(state)
            stream.fingerprints.copy_(fingerprints)
            stream.restoring = True
            # A resumed process constructs a new iterator. In an uninterrupted
            # run, persistent iterators reset without a new global base-seed draw.
            # The RandomSampler still uses the default CPU RNG for shuffling.
            loader.generator = torch.Generator().manual_seed(0)
