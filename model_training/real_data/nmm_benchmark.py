"""Build and verify the larger NMM benchmark from the existing M1/M2 windows. No scoring happens here.

    python -m model_training.real_data.nmm_benchmark build  --deepsif-root ... --m2r ... --cache NEW_DIR
    python -m model_training.real_data.nmm_benchmark verify --deepsif-root ... --m2r ... --cache DIR

`Benchmark.case(sample_id, condition)` then `Benchmark.eeg(case, background, snr)` give a scorer its inputs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256 as hash_bytes
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.sparse.csgraph import connected_components

from model_training.real_data.ictal_evaluator import sha256
from model_training.real_data.m2_eval import read_archives
from model_training.real_data.m2r_size_masks import shrink
from model_training.real_data.m2r_timing import AFTER, BEFORE, isolate, place

HERE = Path(__file__).resolve().parent / "nmm_benchmark"
ROOT = Path(__file__).resolve().parents[2]
SEED = 20261224
MAX_REPLICATES, ROUNDS = 6, 4
SPIKE = 8  # The inherited detector's threshold, in unscaled NMM units.
SNR_DB = (5, 10, 15, 20)
BACKGROUND_DB = {"none": None, "bg15": 15, "bg5": 5}
# One factor changes at a time from the pair reference.
CONDITIONS = {
    "single_grown": dict(n=1, size="grown"),
    "single_10": dict(n=1, size="ten"),
    "pair_ref": dict(n=2, size="grown", gap_ms=0, amplitude="equal"),
    "pair_50ms": dict(n=2, size="grown", gap_ms=50, amplitude="equal"),
    "pair_200ms": dict(n=2, size="grown", gap_ms=200, amplitude="equal"),
    "pair_native": dict(n=2, size="grown", gap_ms=0, amplitude="native"),
    "pair_10": dict(n=2, size="ten", gap_ms=0, amplitude="equal"),
}


def adjacency_matrix():
    adjacency = np.zeros((994, 994), bool)
    for i, row in enumerate(loadmat(ROOT / "anatomy/fs_cortex_20k_region_mapping.mat")["nbs"][0]):
        adjacency[i, row.ravel().astype(int) - 1] = True
    return adjacency | adjacency.T


def scan(job):
    """Read one verified archive and keep the windows that hold exactly one usable focal spike."""
    path, gain_hash = job
    rows, data = [], {}
    with TemporaryDirectory(prefix="nmm-bench-") as temporary:
        clips, files, _ = read_archives([path], gain_hash, Path(temporary))
        with tarfile.open(path) as tar:
            members = {m.name.removeprefix("./"): m for m in tar if m.isfile()}
            focus, order = {}, {}
            for center in {c.center for c in clips}:
                focus[center] = np.load(io.BytesIO(tar.extractfile(members[f"a{center}/unscaled_focus.npy"]).read()))
                region = json.load(tar.extractfile(members[f"a{center}/manifest.json"]))
                order[center] = {e["sha256"]: k for k, e in enumerate(region["clips"])}
        for clip in clips:
            bank = loadmat(files[clip.digest], variable_names=["data"])["data"].astype(np.float32)
            raw = focus[clip.center][order[clip.center][clip.digest]]
            off = np.delete(bank, clip.center, axis=1)

            def spikes(x):
                return ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:]) & (x[1:-1] >= SPIKE)).sum(0)

            peak = clip.spike - clip.start
            reason = ("edge" if not BEFORE <= peak < 500 - AFTER else
                      "several focal spikes" if spikes(raw[:, None])[0] != 1 or raw.max() != raw[peak] else
                      "off-focus spike" if spikes(off).any() or off.max() >= SPIKE else
                      "scaled peak moved" if int(np.argmax(bank[:, clip.center])) != peak else "")
            rows.append(dict(center=clip.center, condition=clip.condition, start=clip.start, peak=peak,
                             digest=clip.digest, excluded=reason))
            if not reason:
                data[clip.digest] = bank
    return rows, data


def valid_patches(pool, center, adjacency, hemispheres):
    """The M2-R filter on the published DeepSIF growth candidates."""
    found = []
    for index, row in enumerate(pool[center, 0]):
        q = row[row != 15213].astype(int)
        if (len(q) >= 11 and q[0] == center and len(set(q)) == len(q) and any(set(q) <= h for h in hemispheres)
                and connected_components(adjacency[np.ix_(q, q)], directed=False, return_labels=False) == 1):
            found.append((index, q.tolist()))
    return found


def draw_rounds(units, rng, n_rounds=ROUNDS):
    """Perfect matchings of the foci. No pair of foci repeats and grown patches never overlap. An odd focus sits out."""
    centers, used, rounds = sorted(units), set(), []
    while len(rounds) < n_rounds:
        for _ in range(10000):
            shuffled = rng.permutation(centers)[:len(centers) // 2 * 2].reshape(-1, 2).tolist()
            r = len(rounds)
            keys = {tuple(sorted(p)) for p in shuffled}
            if not keys & used and all(set(units[a]["patches"][r]).isdisjoint(units[b]["patches"][r]) for a, b in shuffled):
                used |= keys
                rounds.append(shuffled)
                break
        else:
            raise ValueError("No valid matching")
    return rounds


def build(args):
    run = json.loads((args.m2r / "attenuation/manifest.json").read_bytes())
    geometry = json.loads((args.m2r / "geometry.json").read_bytes())
    gain_hash = sha256(ROOT / "anatomy/leadfield_75_20k.mat")
    archives = [Path(a["path"]) for a in run["archives"]]
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(scan, [(p, gain_hash) for p in archives]))
    windows = pd.DataFrame([r for rows, _ in parts for r in rows])
    banks = {k: v for _, data in parts for k, v in data.items()}
    adjacency = adjacency_matrix()
    distances = loadmat(args.deepsif_root / "anatomy/dis_matrix_fs_20k.mat")["raw_dis_matrix"]
    region_of = loadmat(ROOT / "anatomy/fs_cortex_20k_region_mapping.mat")["rm"].ravel()
    cortex = loadmat(ROOT / "anatomy/fs_cortex_20k.mat")
    hemispheres = [set(region_of[cortex[k].ravel().astype(int) - 1]) for k in ("left_ind", "right_ind")]
    candidates = loadmat(args.m2r / "candidates.mat")["selected_region_all"]
    units = {}
    for clip in run["clips"]:
        center = clip["center"]
        rng = np.random.default_rng([SEED, center])
        usable = windows[(windows.center == center) & (windows.excluded == "")].sort_values(["condition", "start"])
        digests = [str(d) for d in rng.permutation(usable.digest.to_numpy())[:MAX_REPLICATES]]
        options = valid_patches(candidates, center, adjacency, hemispheres)
        picks = rng.choice(len(options), max(ROUNDS, len(digests)), replace=len(options) < max(ROUNDS, len(digests)))
        units[center] = dict(scale=clip["archived_positive_peak_scale"], windows=digests,
                             peaks=[int(usable.set_index("digest").peak[d]) for d in digests],
                             candidates=[int(options[i][0]) for i in picks], patches=[options[i][1] for i in picks])
    rng = np.random.default_rng(SEED)
    cases = []
    for center in sorted(units):
        for r in range(len(units[center]["windows"])):
            cases.append(dict(sample_id=f"s{center}r{r}", foci=[center], replicate=r, windows=[units[center]["windows"][r]],
                              peak=units[center]["peaks"][r]))
    for r, matching in enumerate(draw_rounds(units, rng)):
        for pair in matching:
            a, b = pair
            cases.append(dict(sample_id=f"p{a}-{b}r{r}", foci=pair, replicate=r,
                              windows=[units[c]["windows"][r % len(units[c]["windows"])] for c in pair],
                              middle=int(rng.integers(BEFORE + 50, 500 - AFTER - 50)),
                              separation_mm=float(distances[np.ix_(units[a]["patches"][r], units[b]["patches"][r])].min())))
    for i, case in enumerate(cases):
        case["noise_seed"] = int(np.random.SeedSequence([SEED, i]).generate_state(1)[0])
    used = sorted({d for c in cases for d in c["windows"]})
    args.cache.mkdir(parents=True, exist_ok=False)
    np.save(args.cache / "windows.npy", np.stack([banks[d] for d in used]))
    args.dest.mkdir(exist_ok=True, parents=True)
    windows.to_csv(args.dest / "windows.csv", index=False)
    manifest = dict(
        seed=SEED, half_mm=geometry["half_mm"], conditions=CONDITIONS, background_db=BACKGROUND_DB, snr_db=SNR_DB,
        kernel=dict(before=BEFORE, after=AFTER), windows=used, window_cache_sha256=sha256(args.cache / "windows.npy"),
        archives_sha256=[a["sha256"] for a in run["archives"]], geometry_candidates_sha256=sha256(args.m2r / "candidates.mat"),
        inputs_sha256={"leadfield_75_20k.mat": gain_hash,
                       "dis_matrix_fs_20k.mat": sha256(args.deepsif_root / "anatomy/dis_matrix_fs_20k.mat"),
                       "fs_cortex_20k_region_mapping.mat": sha256(ROOT / "anatomy/fs_cortex_20k_region_mapping.mat")},
        units={str(k): v for k, v in units.items()}, cases=cases)
    (args.dest / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(windows.assign(excluded=windows.excluded.replace("", "USABLE")).groupby(["center", "excluded"]).size().unstack(fill_value=0))
    print({c: (len(u["windows"]), sorted(map(len, u["patches"]))) for c, u in units.items()}, len(cases), "cases")


class Benchmark:
    def __init__(self, deepsif_root, cache, manifest=HERE / "manifest.json"):
        self.m = json.loads(Path(manifest).read_bytes())
        distances_path = Path(deepsif_root) / "anatomy/dis_matrix_fs_20k.mat"
        for path in (ROOT / "anatomy/leadfield_75_20k.mat", distances_path, ROOT / "anatomy/fs_cortex_20k_region_mapping.mat"):
            if sha256(path) != self.m["inputs_sha256"][path.name]:
                raise ValueError(f"Input differs: {path}")
        if sha256(Path(cache) / "windows.npy") != self.m["window_cache_sha256"]:
            raise ValueError("Window cache differs from the manifest")
        self.banks = np.load(Path(cache) / "windows.npy", mmap_mode="r")
        self.row = {d: i for i, d in enumerate(self.m["windows"])}
        self.gain = loadmat(ROOT / "anatomy/leadfield_75_20k.mat")["fwd"].astype(np.float64)
        self.distances = loadmat(distances_path)["raw_dis_matrix"]
        self.adjacency = adjacency_matrix()
        self.cases = {c["sample_id"]: c for c in self.m["cases"]}

    def pairs_of(self):
        """Every (sample_id, condition) in the benchmark."""
        return [(s, k) for s, c in self.cases.items() for k, v in self.m["conditions"].items() if v["n"] == len(c["foci"])]

    def source(self, center, patch, bank, scale):
        weights = np.exp(-self.distances[center, patch] ** 2 / (2 * (0.8493 * self.m["half_mm"]) ** 2)).astype(np.float32)
        trace = np.asarray(bank[:, center], np.float32)
        kernel = isolate(trace * np.float32(np.float64(scale) / trace.max()))  # float64 ratio, as in M2-R
        topography = self.gain[:, patch] @ weights
        return dict(center=center, patch=np.array(patch), weights=weights, kernel=kernel, topography=topography,
                    scalp=float(np.std(topography) * kernel.max()))

    def case(self, sample_id, condition):
        c, rule = self.cases[sample_id], self.m["conditions"][condition]
        if rule["n"] != len(c["foci"]):
            raise ValueError("Condition does not match the source count")
        sources = []
        for center, digest in zip(c["foci"], c["windows"]):
            patch = self.m["units"][str(center)]["patches"][c["replicate"]]
            if rule["size"] == "ten":
                patch = shrink(patch, self.adjacency, self.distances)
            sources.append(self.source(center, patch, self.banks[self.row[digest]], self.m["units"][str(center)]["scale"]))
        strongest = max(s["scalp"] for s in sources)
        order = sorted(range(len(sources)), key=lambda i: -sources[i]["scalp"])
        first = c["middle"] - rule["gap_ms"] // 4 if rule["n"] == 2 else c["peak"]
        for i, s in enumerate(sources):
            gain = strongest / s["scalp"] if rule.get("amplitude") == "equal" else 1
            s["peak"] = first + (rule["gap_ms"] // 2 if i else 0)
            s["trace"] = place(s["kernel"] * np.float32(gain), s["peak"])
            s["rank"] = "strong" if i == order[0] else "weak"
        foreground = sum(s["topography"][:, None] * s["trace"][None] for s in sources).astype(np.float32)
        # Background is the first window's own run with every labelled region silenced.
        bank = np.array(self.banks[self.row[c["windows"][0]]], np.float64)
        bank -= bank.mean(0)
        bank[:, np.concatenate([s["patch"] for s in sources])] = 0
        background = (self.gain @ bank.T).astype(np.float32)
        live = np.zeros(500, bool)
        for s in sources:
            live[max(0, s["peak"] - 99):s["peak"] + 101] = True
        noise = np.random.RandomState(c["noise_seed"]).standard_normal((75, 500)).astype(np.float32)
        return dict(sample_id=sample_id, condition=condition, sources=sources, foreground=foreground,
                    background=background, live=live, noise=noise,
                    truth=np.unique(np.concatenate([s["patch"] for s in sources])))

    def parts(self, case, background, snr):
        """Unnormalised foreground, background and sensor noise. Only the foreground sets both levels."""
        fg, level = case["foreground"], self.m["background_db"][background]
        noise = case["noise"] * np.float32(np.linalg.norm(fg) / (np.linalg.norm(case["noise"]) * 10 ** (snr / 20)))
        if level is None:
            return fg, np.zeros_like(fg), noise
        live = case["live"]
        ratio = np.linalg.norm(fg[:, live]) / np.linalg.norm(case["background"][:, live])
        return fg, case["background"] * np.float32(ratio / 10 ** (level / 20)), noise

    def eeg(self, case, background, snr):
        fg, bg, noise = self.parts(case, background, snr)
        mixed = fg + bg + noise if background != "none" else fg + noise
        return (mixed / np.abs(mixed).max()).astype(np.float32)


def check(job):
    """Rebuild a share of the cases from the manifest and test every property the protocol promises."""
    root, cache, keys, *manifest = job
    b = Benchmark(root, cache, *manifest)
    rows = []
    for sample_id, condition in keys:
        case = b.case(sample_id, condition)
        rule, sources = CONDITIONS[condition], case["sources"]
        for s in sources:
            q = s["patch"]
            assert q[0] == s["center"] and len(set(q)) == len(q) and s["weights"][0] == 1
            assert connected_components(b.adjacency[np.ix_(q, q)], directed=False, return_labels=False) == 1
            assert len(q) == 10 if rule["size"] == "ten" else 11 <= len(q) <= 70
            assert int(np.argmax(s["trace"])) == s["peak"]
        assert len(case["truth"]) == sum(len(s["patch"]) for s in sources), "patches overlap"
        if rule["n"] == 2:
            assert 2 * (sources[1]["peak"] - sources[0]["peak"]) == rule["gap_ms"]
            amplitude = [np.std(s["topography"]) * s["trace"].max() for s in sources]
            assert rule["amplitude"] == "native" or np.isclose(*amplitude, rtol=1e-5)
        for background in BACKGROUND_DB:
            for snr in SNR_DB:
                fg, bg, noise = b.parts(case, background, snr)
                eeg = b.eeg(case, background, snr)
                live = case["live"]
                assert eeg.shape == (75, 500) and np.isfinite(eeg).all() and np.isclose(np.abs(eeg).max(), 1)
                assert np.isclose(20 * np.log10(np.linalg.norm(fg) / np.linalg.norm(noise)), snr, atol=1e-3)
                if background != "none":
                    got = 20 * np.log10(np.linalg.norm(fg[:, live]) / np.linalg.norm(bg[:, live]))
                    assert np.isclose(got, BACKGROUND_DB[background], atol=1e-3)
                rest = bg + noise
                rows.append(dict(
                    sample_id=sample_id, condition=condition, background=background, snr_db=snr,
                    n_true=len(case["truth"]), total_snr_db=20 * np.log10(np.linalg.norm(fg) / np.linalg.norm(rest)),
                    eeg_peak=int(np.argmax(eeg.std(0))), first_spike=min(s["peak"] for s in sources),
                    last_spike=max(s["peak"] for s in sources), eeg_sha256=hash_bytes(eeg.tobytes()).hexdigest()))
    return rows


def m2r_singles(args, b):
    """Yield the 48 published M2-R single-spike inputs, rebuilt by this module's assembly code."""
    run = json.loads((args.m2r / "attenuation/manifest.json").read_bytes())
    wanted = {c["digest"] for c in run["clips"]}
    members = {c["member"] for c in run["clips"]}
    banks = {}
    for archive in run["archives"]:
        with tarfile.open(archive["path"]) as tar:
            for m in tar:
                if m.isfile() and m.name.removeprefix("./") in members:
                    payload = tar.extractfile(m).read()
                    if hash_bytes(payload).hexdigest() in wanted:
                        banks[hash_bytes(payload).hexdigest()] = loadmat(io.BytesIO(payload))["data"]
    for i, clip in enumerate(run["clips"]):
        s = b.source(clip["center"], clip["patch"], banks[clip["digest"]], clip["archived_positive_peak_scale"])
        peak = clip["spike"] - clip["start"]
        trace = place(s["kernel"], peak)
        fg = (s["topography"][:, None] * trace[None]).astype(np.float32)
        noise = np.random.RandomState(run["cases"][i]["noise_seed"]).standard_normal((75, 500)).astype(np.float32)
        for snr in SNR_DB:
            yield i, snr, b.eeg(dict(foreground=fg, noise=noise), "none", snr), s, peak, trace


def parity(args):
    """The same assembly code must reproduce the published M2-R timing inputs for the 12 single spikes."""
    old = pd.read_csv(args.m2r.parent / "m2r-followup-20261223/timing/per_case.csv", dtype={"sample_id": str},
                      usecols=["sample_id", "n_sources", "arm", "snr_db", "eeg_sha256"])
    old = old[(old.n_sources == 1) & (old.arm == "native_native")].drop_duplicates(["sample_id", "snr_db"])
    expected = old.set_index(["sample_id", "snr_db"]).eeg_sha256
    matched = sum(hash_bytes(eeg.tobytes()).hexdigest() == expected[str(i), snr]
                  for i, snr, eeg, *_ in m2r_singles(args, Benchmark(args.deepsif_root, args.cache)))
    if matched != 48:
        raise ValueError(f"Only {matched} of 48 M2-R inputs reproduced")
    return matched


def verify(args):
    keys = Benchmark(args.deepsif_root, args.cache).pairs_of()
    with ProcessPoolExecutor(5) as pool:
        old = pool.submit(parity, args)
        shares = [pool.submit(check, (args.deepsif_root, args.cache, keys[i::4])) for i in range(4)]
        frame = pd.DataFrame([r for s in shares for r in s.result()])
        print("M2-R single inputs reproduced byte for byte:", old.result(), "of 48")
    frame = frame.sort_values(["sample_id", "condition", "background", "snr_db"]).reset_index(drop=True)
    assert len(frame) == len(keys) * len(BACKGROUND_DB) * len(SNR_DB) and frame.eeg_sha256.is_unique
    path = HERE / "eeg_inputs.csv"
    if path.exists():
        before = pd.read_csv(path)
        assert (before.eeg_sha256 == frame.eeg_sha256).all(), "Rebuilt EEG differs from the committed hashes"
        print("All", len(frame), "EEG hashes match the committed table")
    else:
        frame.round(4).to_csv(path, index=False)
        print("Wrote", len(frame), "EEG hashes")
    at_spike = np.minimum((frame.eeg_peak - frame.first_spike).abs(), (frame.eeg_peak - frame.last_spike).abs()) <= 25
    print(frame.assign(eeg_peak_within_50ms=at_spike).groupby(["condition", "background"]).agg(
        n=("sample_id", "size"), true_regions=("n_true", "mean"), total_snr=("total_snr_db", "mean"),
        eeg_peak_within_50ms=("eeg_peak_within_50ms", "mean")).round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("build", "verify"))
    for option in ("deepsif-root", "m2r", "cache"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--dest", type=Path, default=HERE, help="Where build writes the manifest")
    arguments = parser.parse_args()
    (build if arguments.step == "build" else verify)(arguments)
