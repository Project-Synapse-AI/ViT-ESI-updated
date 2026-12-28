"""Training and validation data for ViTESI from the NMM run of 27 December 2026. M3 and M4 foci cannot be loaded.

    python -m model_training.real_data.nmm_training build --dest model_training/results/nmm-train --growth DIR --out DIR

`build` reads only verified archives whose foci are all training or validation foci, and can run as tasks arrive.
Sources, falloff, background, sensor noise and EEG scaling are the benchmark's own functions, so a training input
follows the same recipe as a test input. Every random choice depends only on the seed and the case number, never on the
number of workers. Each focus is used equally often, however many windows it has.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch
from torch.utils.data import Dataset, Sampler

from model_training.real_data.ictal_evaluator import sha256
from model_training.real_data.m3_inputs import HALF_MM, growth
from model_training.real_data.nmm_benchmark import (AFTER, BACKGROUND_DB, BEFORE, ROOT, SNR_DB, Benchmark, adjacency_matrix,
                                                    place, scan, valid_patches)

PILOT = Path(__file__).resolve().parent / "nmm_pilot"
PLAN, M3_PLAN = PILOT / "train_foci.json", PILOT / "m3_foci.json"
SEED = 20261229
SPLITS = ("train", "validation")
MAX_GAP = 100  # samples, 200 ms: the largest gap in the benchmark's pairs
WINDOWS_PER_VALIDATION_FOCUS = 6


def allowed_foci():
    """{focus: split} for training and validation. Fails if the plan mixes them with M3, development or M4 foci."""
    plan, m3 = json.loads(PLAN.read_bytes()), json.loads(M3_PLAN.read_bytes())
    split = {f: s for foci, names in zip(plan["tasks"], plan["splits"], strict=True) for f, s in zip(foci, names, strict=True)}
    forbidden = {f for t in m3["tasks"] for f in t} | set(m3["excluded"]) | set(plan["excluded"]) | {f for f, s in split.items() if s == "m4"}
    allowed = {f: s for f, s in split.items() if s in SPLITS}
    if set(allowed) & forbidden or len(split) != plan["count"] or len(forbidden) != 372 or len(allowed) != 272:
        raise ValueError("The plan does not separate training from test foci")
    return allowed


def build_archive(job):
    task, archive, digest, gain_hash, pool, folder = job
    if (folder / "index.json").exists():
        return folder
    allowed = allowed_foci()
    foci = json.loads(PLAN.read_bytes())["tasks"][task]
    if not set(foci) <= set(allowed):
        raise ValueError(f"Task {task} holds a test focus")
    if sha256(archive) != digest:
        raise ValueError(f"Archive changed since verification: {archive}")
    rows, banks = scan((archive, gain_hash))
    if not {r["center"] for r in rows} <= set(foci):
        raise ValueError(f"Task {task} holds an unplanned focus")
    adjacency = adjacency_matrix()
    region_of = loadmat(ROOT / "anatomy/fs_cortex_20k_region_mapping.mat")["rm"].ravel()
    cortex = loadmat(ROOT / "anatomy/fs_cortex_20k.mat")
    hemispheres = [set(region_of[cortex[k].ravel().astype(int) - 1]) for k in ("left_ind", "right_ind")]
    windows = sorted((r for r in rows if not r["excluded"]), key=lambda r: (r["center"], r["start"]))
    units = {f: dict(split=allowed[f], patches=[q for _, q in valid_patches({(f, 0): pool[f]}, f, adjacency, hemispheres)],
                     windows=[dict(row=i, peak=int(w["peak"]), digest=str(w["digest"])) for i, w in enumerate(windows) if w["center"] == f])
             for f in foci}
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "banks.npy", np.stack([banks[w["digest"]] for w in windows]) if windows else np.empty((0, 500, 994), np.float32))
    partial = folder / "index.tmp"
    partial.write_text(json.dumps(dict(task=task, archive_sha256=digest, plan_sha256=sha256(PLAN), leadfield_sha256=gain_hash,
                                       banks_sha256=sha256(folder / "banks.npy"), units=units)), encoding="utf-8")
    os.replace(partial, folder / "index.json")
    return folder


def build(args):
    verified = json.loads((args.dest / "verified.json").read_text())
    if verified["plan_sha256"] != sha256(PLAN):
        raise SystemExit("The archives were verified against another plan")
    allowed, tasks = allowed_foci(), json.loads(PLAN.read_bytes())["tasks"]
    pool, gain_hash = growth(args.growth), sha256(ROOT / "anatomy/leadfield_75_20k.mat")
    jobs = [(int(t), args.dest / a["run"] / f"task-{int(t):03d}/results.tar.gz", a["sha256"], gain_hash,
             {f: pool[f] for f in tasks[int(t)]}, args.out / f"task-{int(t):03d}")
            for t, a in verified["archives"].items() if set(tasks[int(t)]) <= set(allowed)]
    with ProcessPoolExecutor(2) as executor:
        done = list(executor.map(build_archive, jobs))
    for split in SPLITS:
        data = Library(args.out, split)
        print(split, len(data.foci), "foci,", sum(len(u["windows"]) for u in data.units.values()), "windows,", len(data.empty), "empty foci", data.empty)
    print(len(done), "of", sum(set(t) <= set(allowed) for t in tasks), "training and validation archives")


class Library(Benchmark):
    """The windows and patches of one split. Inherits `source`, `parts` and `eeg` from the benchmark."""

    def __init__(self, folder, split):
        if split not in SPLITS:
            raise ValueError(f"No such split for training: {split}")
        allowed = allowed_foci()
        gain_path, distances_path = ROOT / "anatomy/leadfield_75_20k.mat", ROOT / "anatomy/dis_matrix_fs_20k.mat"
        if sha256(distances_path) != json.loads(PLAN.read_bytes())["inputs_sha256"][distances_path.name]:
            raise ValueError("Distances differ from the plan's")
        self.m = dict(half_mm=HALF_MM, background_db=BACKGROUND_DB)
        self.gain = loadmat(gain_path)["fwd"].astype(np.float64)
        self.distances = loadmat(distances_path)["raw_dis_matrix"]
        self.units, self.paths, self.open, self.empty, seen = {}, {}, {}, [], {}
        plan_hash, gain_hash = sha256(PLAN), sha256(gain_path)
        for path in sorted(Path(folder).glob("task-*/index.json")):
            part = json.loads(path.read_text())
            if part["plan_sha256"] != plan_hash or part["leadfield_sha256"] != gain_hash:
                raise ValueError(f"{path} was built from another plan or leadfield")
            for focus, unit in part["units"].items():
                focus = int(focus)
                if allowed.get(focus) != unit["split"] or focus in self.units:
                    raise ValueError(f"Focus {focus} is not a {unit['split']} focus of the plan, or is repeated")
                for w in unit["windows"]:
                    if seen.setdefault(w["digest"], focus) != focus:
                        raise ValueError(f"One window under two foci: {focus}, {seen[w['digest']]}")
                if unit["split"] != split:
                    continue
                if not unit["windows"]:
                    self.empty.append(focus)
                    continue
                self.units[focus], self.paths[focus] = unit, path.with_name("banks.npy")
        self.foci = sorted(self.units)

    def bank(self, focus, row):
        path = self.paths[focus]
        if path not in self.open:
            self.open[path] = np.load(path, mmap_mode="r")
        return np.asarray(self.open[path][row])

    def __getstate__(self):  # workers open their own files
        return self.__dict__ | dict(open={})

    def assemble(self, foci, windows, patches, peaks, ratios, noise):
        """One case, step by step as in `Benchmark.case`. `ratios` sets the scalp strength relative to the first source."""
        banks = [self.bank(f, w["row"]) for f, w in zip(foci, windows, strict=True)]
        sources = [self.source(f, p, b, 1.0) for f, p, b in zip(foci, patches, banks, strict=True)]
        for s, peak, ratio in zip(sources, peaks, ratios, strict=True):
            s["peak"] = peak
            s["trace"] = place(s["kernel"] * np.float32(ratio * sources[0]["scalp"] / s["scalp"]), peak)
        foreground = sum(s["topography"][:, None] * s["trace"][None] for s in sources).astype(np.float32)
        quiet = banks[0].astype(np.float64)
        quiet -= quiet.mean(0)
        quiet[:, np.concatenate([s["patch"] for s in sources])] = 0
        live = np.zeros(500, bool)
        for s in sources:
            live[max(0, s["peak"] - 99):s["peak"] + 101] = True
        return dict(sources=sources, foreground=foreground, background=(self.gain @ quiet.T).astype(np.float32), live=live, noise=noise,
                    truth=np.unique(np.concatenate([s["patch"] for s in sources])))

    def pair(self, case, background, snr, sign=1):
        """(EEG 75 x 500, source 994 x 500), both divided by the largest absolute EEG value, as in the SEREEGA training."""
        parts = self.parts(case, background, snr)
        mixed = parts[0] + parts[1] + parts[2] if background != "none" else parts[0] + parts[2]
        largest = np.abs(mixed).max()
        source = np.zeros((994, 500), np.float32)
        for s in case["sources"]:
            source[s["patch"]] += s["weights"][:, None] * s["trace"][None]
        return torch.from_numpy(sign * (mixed / largest).astype(np.float32)), torch.from_numpy(sign * (source / largest).astype(np.float32))


class TrainingCases(Dataset):
    """An endless list of cases. Case `k` is always the same for one seed. Use with `Epochs`."""

    def __init__(self, library, seed, size=6000, flips=False):
        self.library, self.seed, self.size, self.flips = library, seed, size, flips

    def __len__(self):
        return self.size

    def draw(self, k):
        lib = self.library
        block, place_in_block = divmod(k, len(lib.foci))
        first = lib.foci[np.random.default_rng([SEED, self.seed, 0, block]).permutation(len(lib.foci))[place_in_block]]
        rng = np.random.default_rng([SEED, self.seed, 1, k])
        pick = lambda options: options[int(rng.integers(len(options)))]
        foci, patches = [first], [pick(lib.units[first]["patches"])]
        if rng.random() < 0.5:
            for _ in range(1000):
                second = pick(lib.foci)
                patch = pick(lib.units[second]["patches"])
                if set(patch).isdisjoint(patches[0]):
                    foci, patches = foci + [second], patches + [patch]
                    break
            else:
                raise ValueError("No second patch without overlap")
        windows = [pick(lib.units[f]["windows"]) for f in foci]
        gap = int(rng.integers(MAX_GAP + 1)) if len(foci) == 2 else 0
        peak = int(rng.integers(BEFORE, 500 - AFTER - gap))
        order = rng.permutation(len(foci))  # either source may come first
        peaks = [peak + gap * int(i) for i in order]
        ratios = [1.0] + [float(rng.uniform(0.5, 1))] * (len(foci) - 1)
        background, snr = pick(list(BACKGROUND_DB)), int(pick(SNR_DB))
        noise = rng.standard_normal((75, 500)).astype(np.float32)
        return dict(foci=foci, windows=windows, patches=patches, peaks=peaks, ratios=ratios, noise=noise), background, snr

    def __getitem__(self, k):
        case, background, snr = self.draw(k)
        # A separate generator, so runs with and without flips see otherwise identical cases.
        sign = -1 if self.flips and np.random.default_rng([SEED, self.seed, 2, k]).random() < 0.5 else 1
        return self.library.pair(self.library.assemble(**case), background, snr, sign)


class Epochs(Sampler):
    """Case numbers that keep counting from one epoch to the next, so every epoch has new cases."""

    def __init__(self, size):
        self.size, self.epoch = size, 0

    def __len__(self):
        return self.size

    def __iter__(self):
        start = self.epoch * self.size
        self.epoch += 1
        return iter(range(start, start + self.size))


class ValidationCases(Dataset):
    """The same single-spike cases for every run: each focus has six, each at every background and SNR of the benchmark.

    All foci have the same number of cases, so a plain mean over cases is a mean over foci.
    """

    def __init__(self, library, flips=False):
        self.library, self.flips = library, flips
        self.keys = [(f, r, b, s) for f in library.foci for r in range(WINDOWS_PER_VALIDATION_FOCUS) for b in BACKGROUND_DB for s in SNR_DB]

    def __len__(self):
        return len(self.keys)

    def case(self, focus, r):
        unit = self.library.units[focus]
        order = np.random.default_rng([SEED, 3, focus]).permutation(len(unit["windows"]))
        rng = np.random.default_rng([SEED, 4, focus, r])
        window = unit["windows"][order[r % len(order)]]
        patch = unit["patches"][int(rng.integers(len(unit["patches"])))]
        return self.library.assemble([focus], [window], [patch], [int(rng.integers(BEFORE, 500 - AFTER))], [1.0],
                                     rng.standard_normal((75, 500)).astype(np.float32))

    def __getitem__(self, i):
        focus, r, background, snr = self.keys[i]
        return self.library.pair(self.case(focus, r), background, snr, -1 if self.flips and r % 2 else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("build",))
    for name in ("dest", "growth", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
