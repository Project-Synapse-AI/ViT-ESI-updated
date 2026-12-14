"""Generate fresh, seeded TVB clips with the existing Octave per-region extractor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
ATLAS_ALIASES = {7: 994, 325: 997, 921: 996, 949: 995}
DT_MS = 0.5
EXTRACTION_DECIMATION = 4
CHUNK_MS = 5000
CONDITIONS = ((0.087, 1.0), (0.080, 1.7), (0.083, 1.5))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def octave_arg(value):
    return "'" + str(value).replace("'", "''") + "'"


def extract_region(center, region_dir, extractor_dir, leadfield_name):
    from scipy.io import loadmat
    import numpy as np

    source = (extractor_dir / "process_region.m").read_text(encoding="utf-8")
    # Keep the inherited detector and scoring rules. Accept empty conditions
    # and write intermediates in the format SciPy reads for the timebase audit.
    replacements = {
        "save([fn '_ds.mat'], 'all_data', 'all_time')":
            "save('-mat7-binary', [fn '_ds.mat'], 'all_data', 'all_time')",
        "        % Scale NMM\n": "        if ~isempty(spike_time)\n        % Scale NMM\n",
        "        % Save clip info\n": "        end\n        % Save clip info\n",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"Incompatible Octave extractor near {old.strip()}")
        source = source.replace(old, new)
    compat_dir = region_dir / "extractor"
    compat_dir.mkdir()
    compatible = compat_dir / "process_region.m"
    compatible.write_text(source, encoding="utf-8")
    call = f"addpath({octave_arg(compat_dir)}); process_region({center}, 'fresh', {octave_arg(leadfield_name)}, {octave_arg(region_dir)});"
    with (region_dir / "extraction.log").open("w", encoding="utf-8") as log:
        subprocess.run(["octave", "--quiet", "--no-window-system", "--eval", call],
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
    raw = region_dir / "source/raw_nmm" / f"a{center}"
    downsampled = list(raw.glob("*_ds.mat"))
    if len(downsampled) != len(CONDITIONS):
        raise ValueError(f"Region {center}: missing downsampled time vectors")
    for path in downsampled:
        times = loadmat(path, variable_names=["all_time"])["all_time"].ravel()
        if len(times) < 500 or not np.allclose(np.diff(times), DT_MS * EXTRACTION_DECIMATION):
            raise ValueError(f"Region {center}: extractor did not preserve the 500 Hz timebase")
    clips = sorted((region_dir / f"source/nmm_fresh/a{center}").glob("nmm_*.mat"))
    checkpoints = list((region_dir / "source/nmm_fresh/clip_info").glob(f"iter*/iter_*_i_{center}.mat"))
    if len(checkpoints) != len(CONDITIONS):
        raise ValueError(f"Region {center}: extractor did not report all conditions; see extraction.log")
    clip_manifest = []
    for path in clips:
        data = loadmat(path, variable_names=["data"])["data"]
        if data.shape != (500, 994) or not np.isfinite(data).all():
            raise ValueError(f"Invalid extracted clip: {path}")
        clip_manifest.append({"path": path.relative_to(region_dir).as_posix(), "sha256": digest(path)})
    return clip_manifest, digest(compatible)


def generate_region(job):
    import numpy as np
    from scipy.io import loadmat, savemat
    from tvb.datatypes import connectivity
    from tvb.simulator import coupling, integrators, models, monitors, noise, simulator

    center, args = job
    region_dir = args.out / f"a{center}"
    region_dir.mkdir(parents=True, exist_ok=False)
    raw = region_dir / "source/raw_nmm" / f"a{center}"
    raw.mkdir(parents=True)
    anatomy = region_dir / "anatomy"
    anatomy.mkdir()
    leadfield = ROOT / "anatomy/leadfield_75_20k.mat"
    shutil.copy2(leadfield, anatomy / leadfield.name)
    started = time.monotonic()
    conn = connectivity.Connectivity.from_file(str(args.connectivity))
    conn.configure()
    if conn.number_of_regions != 998:
        raise ValueError("Expected the inherited 998-node connectivity")
    excitation = np.full(998, 3.25)
    excitation[ATLAS_ALIASES.get(center, center)] = 3.5
    seeds = []
    for i, (mean, deviation) in enumerate(CONDITIONS):
        initial, stochastic = map(int, np.random.SeedSequence([args.seed, center, i]).generate_state(2))
        seeds.append({"condition": i, "initial_state": initial, "stochastic": stochastic})
        np.random.seed(initial)
        jansen_rit = models.JansenRit(A=excitation, mu=np.array(mean), v0=np.array([6.]),
                                     p_max=np.array([0.15]), p_min=np.array([0.03]))
        sigma = np.zeros(6)
        sigma[4] = np.asarray((jansen_rit.a * 3.25 * 0.5 * (jansen_rit.p_max - jansen_rit.p_min)
                               * deviation) ** 2 / 2.).item()
        stochastic_noise = noise.Additive(nsig=sigma, noise_seed=stochastic,
                                          random_stream=np.random.RandomState(stochastic))
        sim = simulator.Simulator(model=jansen_rit, connectivity=conn, coupling=coupling.SigmoidalJansenRit(a=np.array([1.])),
                                  integrator=integrators.HeunStochastic(dt=DT_MS, noise=stochastic_noise),
                                  monitors=(monitors.Raw(),)).configure()
        for chunk in range(args.chunks):
            ((t, states),) = sim.run(simulation_length=CHUNK_MS)
            if len(t) < 2 or not np.allclose(np.diff(t), DT_MS):
                raise ValueError(f"Region {center}: unexpected TVB time step")
            data = (states[:, 1, :, 0] - states[:, 2, :, 0]).astype(np.float32)
            for target, source in ATLAS_ALIASES.items():
                data[:, target] = data[:, source]
            packed = data[:, :994].copy()
            if not np.isfinite(packed).all():
                raise ValueError(f"Region {center}: non-finite TVB output")
            savemat(raw / f"mean_iter_{i}_a_iter_{center}_{chunk}.mat", {"data": packed, "time": t, "A": excitation})
        print(f"region {center}: generated condition {i + 1}/{len(CONDITIONS)}", flush=True)
    generation_seconds = time.monotonic() - started
    clip_manifest, compatible_sha = extract_region(center, region_dir, args.extractor_dir, leadfield.name)
    record = {
        "region": center, "seed": args.seed, "condition_seeds": seeds, "chunks_per_condition": args.chunks,
        "purpose": "generation smoke" if args.chunks < 10 else "fresh pilot",
        "tvb_time_step_ms": DT_MS, "sampling_rate_hz": 1000 / (DT_MS * EXTRACTION_DECIMATION),
        "connectivity_sha256": digest(args.connectivity), "leadfield_sha256": digest(leadfield),
        "extractor_sha256": digest(args.extractor_dir / "process_region.m"), "compatible_extractor_sha256": compatible_sha,
        "tvb_version": version("tvb-library"), "generation_seconds": generation_seconds,
        "total_seconds": time.monotonic() - started, "clips": clip_manifest,
    }
    (region_dir / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"region {center}: {len(clips)} accepted spikes in {record['total_seconds']:.1f}s", flush=True)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--connectivity", type=Path, required=True)
    p.add_argument("--extractor-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--regions", type=int, nargs="+", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunks", type=int, default=10)
    args = p.parse_args()
    if not shutil.which("octave") or not (args.extractor_dir / "process_region.m").is_file():
        p.error("Octave and the per-region process_region.m extractor are required")
    if not args.connectivity.is_file() or args.seed < 1 or args.workers < 1 or not 1 <= args.chunks <= 10:
        p.error("Supply local connectivity, positive seed/workers, and 1 to 10 chunks")
    if len(set(args.regions)) != len(args.regions) or any(not 0 <= center < 994 for center in args.regions):
        p.error("Regions must be unique IDs in 0..993")
    args.out = args.out.resolve()
    args.connectivity = args.connectivity.resolve()
    args.extractor_dir = args.extractor_dir.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(min(args.workers, len(args.regions))) as pool:
        records = list(pool.map(generate_region, ((center, args) for center in args.regions)))
    (args.out / "summary.json").write_text(json.dumps({
        "regions": len(records), "regions_with_clips": sum(bool(r["clips"]) for r in records),
        "total_clips": sum(len(r["clips"]) for r in records), "records": records,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
