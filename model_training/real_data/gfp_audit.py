"""Compare raw and GFP-scaled source estimates on frozen SEREEGA cases. Design in gfp_audit.md.

`run` scores a range of cases, so ranges can run side by side. `summarize` joins them, checks
them against the published tables and writes paired differences.
"""
import argparse
from hashlib import sha256 as hash_bytes
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.io import loadmat
from skimage.filters import threshold_otsu
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "model_training")]

from load_data import utl_data  # noqa: E402
from model_training.ablation.evaluate import build_model, load_context  # noqa: E402
from model_training.real_data.common_peak import observed_peak, score_peak_map  # noqa: E402
from model_training.real_data.ictal_evaluator import sha256  # noqa: E402
from model_training.real_data.run_baselines import (  # noqa: E402
    PUBLISHED_CODE_BLOB, PUBLISHED_WEIGHTS_SHA256, sloreta_operator, verify_sloreta,
)
from model_training.real_data.shared_protocol import WINDOW_SAMPLES, window_regions  # noqa: E402
from utils import utl  # noqa: E402
from utils.utl_eval import load_module_weights, sample_metrics  # noqa: E402

SNR_DB, SAMPLE_MS, CASES, BATCH = 5, 2, 2000, 16
VIT_SHA256 = {6: "532cbeee32130b0c6145c42f676177f06aca509e4ecf5eef3ae09ac764997ca6",
              3: "aa050e470b7acf98dbcd4ed0ff77ce1c134408c29f2190f26927a4a638048ede"}
DEEPSIF_RELEASE = "03ccfd7525dcd74248af7787e78c5c21f4fbf143"
ACTIVE = (0.1, 0.5)
METHODS = ("ViTESI 6L", "ViTESI 3L", "Original DeepSIF", "sLORETA", "ViTESI 6L thesis input", "ViTESI 3L thesis input")
KEY = ["index", "model", "scaling"]


def load_vit(depth, results):
    found = list((results / f"ablation/a4/depth{depth}-workers4-s0/download/out/training").rglob("VIT_model.pt"))
    if len(found) != 1 or sha256(found[0]) != VIT_SHA256[depth]:
        raise ValueError(f"Expected the frozen A4 depth {depth} checkpoint")
    args = SimpleNamespace(vit_embed_dim=256, vit_depth=depth, vit_heads=8, vit_mlp_dim=512, vit_dropout=0.1)
    model = build_model("VIT", args, 75, 994, 500)
    load_module_weights(model, found[0])
    return model.eval().cuda()


def load_deepsif(root):
    weights = root / "model_weights/model_weights.pt"
    code = subprocess.check_output(["git", "show", f"{DEEPSIF_RELEASE}:network.py"], cwd=root)
    blob = subprocess.check_output(["git", "hash-object", "--stdin"], input=code, cwd=root).decode().strip()
    if sha256(weights) != PUBLISHED_WEIGHTS_SHA256 or blob != PUBLISHED_CODE_BLOB:
        raise ValueError("Expected the released DeepSIF code and weights")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "network.py"
        path.write_bytes(code)
        spec = spec_from_file_location("pinned_deepsif_network", path)
        network = module_from_spec(spec)
        spec.loader.exec_module(network)
    model = network.TemporalInverseNet(
        num_sensor=75, num_source=994, rnn_layer=3, temporal_input_size=500,
        spatial_output="value_activation", spatial_activation="ELU", temporal_activation="ELU")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.eval().cuda()


def gfp_scale(estimate, eeg, gain):
    """Batched `utils.utl.gfp_scaling`: one positive factor per case and time point."""
    projected = torch.einsum("er,brt->bet", gain, estimate).std(dim=1)
    factor = eeg.std(dim=1) / torch.where(projected == 0, torch.ones_like(projected), projected)
    return estimate * factor[:, None], factor


def window_masks(magnitude):
    """GPU version of `shared_protocol.window_regions` for a batch."""
    edges = np.linspace(0, 1, 101)
    masks = []
    for one in magnitude:
        low, high = one.min(), one.max()
        if high <= low:
            masks.append(np.empty(0, int))
            continue
        scaled = (one - low) / (high - low)
        counts = torch.histc(scaled, bins=100, min=0, max=1).cpu().numpy()
        cutoff = float(threshold_otsu(hist=(counts, (edges[:-1] + edges[1:]) / 2)))
        masks.append(torch.nonzero((scaled > cutoff).sum(1) > WINDOW_SAMPLES)[:, 0].cpu().numpy())
    return masks


def load_case(ctx, index):
    ds, key = ctx.dataset, ctx.md_keys[index]
    clean = utl_data.load_eeg_data(ds.eeg_dict, ds.general_config_dict, [key], as_tensor=True).squeeze()
    target = utl_data.load_src_extended_data(js_src=ds.src_dict, js_md=ds.match_dict,
                                             general_config_dict=ds.general_config_dict, ids=[key]).squeeze()
    np.random.seed(index)
    noisy = utl_data.add_noise_snr(SNR_DB, clean, {"white": 1.0})
    legacy = utl_data.tensor_range_scaling(noisy, inf=clean.min(), sup=clean.max())
    md = ds.md_dict[key]
    seeds = [md["seeds"]] if isinstance(md["seeds"], int) else list(md["seeds"])
    patches = [list(md["act_src"][f"patch_{k + 1}"]) for k in range(len(seeds))]
    # The thesis rule keeps only the stronger of the first two sources when their patches overlap.
    kept = list(range(len(seeds)))
    if len(seeds) > 1 and set(patches[0]) & set(patches[1]):
        kept = [int(np.argmax([np.abs(target[s]).max() for s in seeds[:2]]))]
    trace = np.abs(target[seeds])
    # Pulses centred on an odd millisecond peak on two equal samples. Break the tie as the thesis evaluator does,
    # after scaling by the input maximum and rounding to 32 bits.
    rounded = np.abs((target[seeds] / float(legacy.abs().max())).astype(np.float32))
    energy = np.square(target).sum(1)
    strongest = int(energy.argmax())
    level = trace / trace.max(1, keepdims=True)
    return SimpleNamespace(
        index=index, key=key, noisy=noisy.float(), legacy=legacy.float(), target=target, seeds=seeds, patches=patches,
        peaks=rounded.argmax(1), kept=kept, union=np.unique(np.concatenate(patches)).astype(int),
        zones=[utl.get_patch(order=2, idx=s, neighbors=ctx.neighbors) for s in seeds],
        strongest=strongest, strongest_peak=int(np.abs(target[strongest]).argmax()),
        quiet={a: (level < a).all(0) for a in ACTIVE}, eeg_peak=observed_peak(noisy.numpy()))


def thesis_time_and_distance(magnitude, case, coords):
    times, distances = [], []
    for k in case.kept:
        zone, seed, peak = case.zones[k], case.seeds[k], case.peaks[k]
        region = zone[magnitude[zone, peak].argmax()]
        times.append(abs(int(magnitude[region].argmax()) - peak) * SAMPLE_MS)
        distances.append(1000 * np.linalg.norm(coords[seed] - coords[region]))
    return dict(time_err_ms=np.mean(times), thesis_le_mm=np.mean(distances))


def outside(energy_by_time, quiet):
    total = energy_by_time.sum()
    return {f"energy_outside_{a}": float(energy_by_time[quiet[a]].sum() / total) for a in ACTIVE}


def score(magnitude, energy_region, energy_time, mask, case, coords, distances):
    strongest = int(energy_region.argmax())
    hits = np.intersect1d(mask, case.union).size
    return dict(
        **thesis_time_and_distance(magnitude, case, coords),
        seed_time_err_ms=np.mean(np.abs(magnitude[case.seeds].argmax(1) - case.peaks)) * SAMPLE_MS,
        **outside(energy_time, case.quiet),
        whole_le_mm=1000 * np.linalg.norm(coords[case.strongest] - coords[strongest]),
        whole_time_err_ms=abs(int(magnitude[strongest].argmax()) - case.strongest_peak) * SAMPLE_MS,
        window_regions=mask.size, window_precision=hits / mask.size if mask.size else np.nan,
        window_recall=hits / case.union.size, window_f1=2 * hits / (mask.size + case.union.size),
        **score_peak_map(magnitude[:, case.eeg_peak], case.union, distances))


def run(args):
    out = args.out / f"{args.start:04d}-{args.stop:04d}.csv"
    if out.exists() or not 0 <= args.start < args.stop <= CASES or not torch.cuda.is_available():
        raise SystemExit("Needs CUDA, a range inside 0-2000 and a new output file")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    results = args.data_root / "model_training/results"
    leadfield = ROOT / "anatomy/leadfield_75_20k.mat"
    ctx = load_context(args.data_root, "test2k_s1", CASES, SNR_DB, leadfield)
    if len(ctx.md_keys) != CASES or list(ctx.dataset.ids) != ctx.md_keys:
        raise ValueError("Expected the frozen 2,000 cases in their original order")
    coords = ctx.spos.numpy()
    distances = loadmat(args.deepsif_root / "anatomy/dis_matrix_fs_20k.mat")["raw_dis_matrix"]
    operator = sloreta_operator(ctx.fwd)
    verify_sloreta(ctx.fwd.astype(np.float64), operator)
    operator = torch.from_numpy(operator).cuda()
    gain = torch.from_numpy(ctx.fwd).cuda()
    vit = {depth: load_vit(depth, results) for depth in VIT_SHA256}
    deepsif = load_deepsif(args.deepsif_root)
    rows, worst_frame = [], 0.0

    with torch.inference_mode(), threadpool_limits(1):
        for first in range(args.start, args.stop, BATCH):
            cases = [load_case(ctx, i) for i in range(first, min(first + BATCH, args.stop))]
            noisy, legacy = (torch.stack([getattr(c, name) for c in cases]).cuda() for name in ("noisy", "legacy"))
            unit = noisy / noisy.abs().amax((1, 2), keepdim=True)
            unit_legacy = legacy / legacy.abs().amax((1, 2), keepdim=True)
            estimates = {
                "ViTESI 6L": (vit[6](unit), noisy), "ViTESI 3L": (vit[3](unit), noisy),
                "Original DeepSIF": (deepsif(unit.transpose(1, 2).contiguous())["last"].transpose(1, 2), noisy),
                "sLORETA": (torch.einsum("re,bet->brt", operator, noisy.double()).float(), noisy),
                "ViTESI 6L thesis input": (vit[6](unit_legacy), legacy),
                "ViTESI 3L thesis input": (vit[3](unit_legacy), legacy),
            }
            for c in cases:
                energy = np.square(c.target)
                base = dict(index=c.index, sample_id=c.key, n_sources=len(c.seeds), eeg_peak=c.eeg_peak,
                            patch_regions=c.union.size)
                rows.append(dict(**base, model="Truth", scaling="none", **outside(energy.sum(0), c.quiet)))
                gap = np.abs(c.peaks - c.eeg_peak) * SAMPLE_MS
                rows.append(dict(**base, model="EEG peak only", scaling="none", time_err_ms=gap[c.kept].mean(),
                                 seed_time_err_ms=gap.mean(),
                                 whole_time_err_ms=abs(c.eeg_peak - c.strongest_peak) * SAMPLE_MS))
            for model, (raw, eeg) in estimates.items():
                if raw.shape[1:] != (994, 500) or not torch.isfinite(raw).all():
                    raise ValueError(f"{model}: invalid estimate")
                scaled, factor = gfp_scale(raw, eeg, gain)
                # Within a frame the two maps must agree once each is divided by its own maximum.
                shape = [m.abs() / m.abs().amax(1, keepdim=True).clamp_min(torch.finfo(m.dtype).tiny) for m in (raw, scaled)]
                worst_frame = max(worst_frame, float((shape[0] - shape[1]).abs().max()))
                spread = (factor.amax(1) / factor.median(1).values).cpu().numpy()
                for scaling, estimate in (("raw", raw), ("gfp", scaled)):
                    magnitude = estimate.abs().contiguous()
                    energy = magnitude.double().square()
                    by_region, by_time = energy.sum(2).cpu().numpy(), energy.sum(1).cpu().numpy()
                    masks = window_masks(magnitude)
                    host = magnitude.cpu().numpy()
                    for b, c in enumerate(cases):
                        rows.append(dict(index=c.index, sample_id=c.key, n_sources=len(c.seeds), eeg_peak=c.eeg_peak,
                                         patch_regions=c.union.size, model=model, scaling=scaling,
                                         factor_max_over_median=spread[b],
                                         **score(host[b], by_region[b], by_time[b], masks[b], c, coords, distances)))
                        if first == args.start and b < 2:
                            check_references(estimate[b].cpu(), raw[b].cpu(), eeg[b].cpu(), scaling, host[b],
                                             masks[b], c, ctx, rows[-1])
            if (first - args.start) % (BATCH * 10) == 0:
                print(first, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    out.with_suffix(".json").write_text(json.dumps(dict(
        start=args.start, stop=args.stop, largest_within_frame_change=worst_frame, scorer_sha256=code_hashes(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        device=torch.cuda.get_device_name(), torch=torch.__version__), indent=2) + "\n", encoding="utf-8")


def check_references(estimate, raw, eeg, scaling, magnitude, mask, case, ctx, row):
    """The fast paths must agree with the thesis functions and the shared scorer."""
    if scaling == "gfp":
        reference = utl.gfp_scaling(eeg, raw, torch.from_numpy(ctx.fwd))
        torch.testing.assert_close(estimate, reference, rtol=1e-4, atol=1e-4 * float(reference.abs().max()))
    target = torch.from_numpy(case.target / float(case.legacy.abs().max())).float()
    thesis = sample_metrics(target, target, estimate, case.seeds, case.patches, ctx.spos, ctx.neighbors, ctx.t_vec)
    np.testing.assert_allclose([row["time_err_ms"], row["thesis_le_mm"]],
                               [1000 * float(thesis["te"]), 1000 * float(thesis["le"])], atol=1e-3)
    if np.setxor1d(mask, window_regions(magnitude)).size > 1:
        raise ValueError("GPU and shared whole-window masks differ")


def code_hashes():
    here = Path(__file__).parent
    return {name: sha256(here / name) for name in ("gfp_audit.py", "shared_protocol.py", "common_peak.py")}


def interval(values, seed=0):
    values = values[np.isfinite(values)]
    picks = np.random.default_rng(seed).integers(0, len(values), (2000, len(values)))
    return [float(values.mean()), *np.percentile(values[picks].mean(1), [2.5, 97.5]).tolist()]


def summarize(args):
    parts = sorted(args.out.glob("[0-9]*-[0-9]*.csv"))
    notes = [json.loads(p.with_suffix(".json").read_text()) for p in parts]
    if len({json.dumps(n["scorer_sha256"]) + n["commit"] for n in notes}) != 1:
        raise ValueError("Ranges were scored with different code")
    for name, digest in notes[0]["scorer_sha256"].items():
        committed = subprocess.check_output(["git", "show", f"{notes[0]['commit']}:model_training/real_data/{name}"], cwd=ROOT)
        if hash_bytes(committed).hexdigest() != digest:
            raise ValueError(f"{name} was not committed before scoring")
    frame = pd.concat(map(pd.read_csv, parts), ignore_index=True)
    cases = frame["index"].nunique()
    if frame.duplicated(KEY).any() or len(frame) != cases * (2 * len(METHODS) + 2):
        raise ValueError("Missing or repeated rows")
    if cases != CASES and not args.partial:
        raise ValueError(f"Expected {CASES} cases, found {cases}")
    results = args.data_root / "model_training/results"
    table = frame.set_index(KEY).sort_index()
    checks = dict(cases=cases, largest_within_frame_change=max(n["largest_within_frame_change"] for n in notes))

    # 1. Published A4 scores, which ran on a Kaggle GPU, so a few argmax ties may differ.
    for depth in (6, 3):
        old = pd.read_csv(results / f"ablation/a4/depth{depth}-workers4-s0/download/out/eval/test2k_s1/per_sample.csv"
                          ).set_index("index")
        new = table.xs((f"ViTESI {depth}L thesis input", "gfp"), level=("model", "scaling"))
        old = old.loc[new.index]
        checks[f"a4_{depth}L"] = dict(
            le_rows_equal=float(np.isclose(old.LE_mm, new.thesis_le_mm, atol=1e-2).mean()),
            time_rows_equal=float(np.isclose(old.time_err_ms, new.time_err_ms, atol=1e-2).mean()),
            le_mean=[old.LE_mm.mean(), new.thesis_le_mm.mean()], time_mean=[old.time_err_ms.mean(), new.time_err_ms.mean()])
    # 2. Archived raw peak-frame scores.
    columns = ["auprc", "auc", "energy_fraction", "active_regions", "map_recall"]
    archive = pd.read_csv(results / "overnight-2026-12-14/precision-20261220/per_case.csv").set_index(["sample_id", "model"])
    raw = frame[(frame.scaling == "raw") & frame.model.isin(METHODS[:4])].set_index(["sample_id", "model"])
    if not (archive.loc[raw.index, "peak_sample"] == raw.eeg_peak).all():
        raise ValueError("EEG peak differs from the archive, so the noisy input is not the same")
    checks["archive_largest_difference"] = (archive.loc[raw.index, columns] - raw[columns]).abs().max().to_dict()
    checks["archive_masks_different"] = int((archive.loc[raw.index, "active_regions"] != raw.active_regions).sum())
    # Scaling must not change any single-frame score.
    before, after = (table.xs(s, level="scaling") for s in ("raw", "gfp"))
    checks["frame_scores_largest_change"] = (before[columns] - after[columns]).abs().max().to_dict()
    checks["frame_masks_changed"] = int((before.active_regions != after.active_regions).sum())

    matched = [checks[f"a4_{d}L"][k] for d in (6, 3) for k in ("le_rows_equal", "time_rows_equal")]
    # Rounding can move a value across an Otsu bin edge, so a mask may differ by a few regions in rare cases.
    smooth = ["auprc", "auc", "energy_fraction"]
    if (min(matched) < 0.99 or checks["largest_within_frame_change"] > 1e-6
            or max(checks["archive_largest_difference"][c] for c in smooth) > 1e-3
            or max(checks["frame_scores_largest_change"][c] for c in smooth) > 1e-5
            or max(checks["frame_masks_changed"] / len(before), checks["archive_masks_different"] / len(raw)) > 1e-3):
        raise ValueError(f"A check from the design failed: {json.dumps(checks)}")

    measures = ["time_err_ms", "seed_time_err_ms", "energy_outside_0.1", "energy_outside_0.5", "whole_le_mm",
                "whole_time_err_ms", "thesis_le_mm", "window_regions", "window_precision", "window_recall", "window_f1",
                "factor_max_over_median"]
    groups = {"all": frame, "single": frame[frame.n_sources == 1], "multiple": frame[frame.n_sources > 1]}
    means = pd.concat({name: g.groupby(["model", "scaling"], sort=False)[["patch_regions", *measures]].mean()
                       for name, g in groups.items()}, names=["cases"])
    medians = pd.concat({name: g.groupby(["model", "scaling"], sort=False)[measures].median()
                         for name, g in groups.items()}, names=["cases"])
    paired = []
    for name, g in groups.items():
        wide = g[g.scaling != "none"].pivot(index="index", columns=["scaling", "model"], values=measures[:-1])
        for measure in measures[:-1]:
            gain = wide[measure]["raw"] - wide[measure]["gfp"]
            for model in gain:
                paired.append([name, measure, f"{model}: raw minus scaled", *interval(gain[model].to_numpy())])
            for own in METHODS[:2]:
                for other in METHODS[2:4]:
                    paired.append([name, measure, f"{own} gain minus {other} gain",
                                   *interval((gain[own] - gain[other]).to_numpy())])
    paired = pd.DataFrame(paired, columns=["cases", "measure", "contrast", "mean", "low", "high"])
    means.to_csv(args.out / "summary_mean.csv")
    medians.to_csv(args.out / "summary_median.csv")
    paired.to_csv(args.out / "summary_paired.csv", index=False)
    (args.out / "checks.json").write_text(json.dumps(dict(checks, ranges=notes), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))
    print(means.loc["all"].round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summarize"))
    parser.add_argument("--data-root", type=Path, required=True, help="checkout holding simulation/ and results/")
    parser.add_argument("--deepsif-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=CASES)
    parser.add_argument("--partial", action="store_true", help="summarize a smoke run")
    args = parser.parse_args()
    run(args) if args.action == "run" else summarize(args)


if __name__ == "__main__":
    main()
