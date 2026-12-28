"""Head models of the standard 32- and 128-electrode EGI nets, mapped onto the 256-electrode HydroCel net.

    python headmodel_netmap/build_headmodel_netmap.py --repo <185_head-training clone> --net 32 --select_only   # no fsaverage needed
    python headmodel_netmap/build_headmodel_netmap.py --repo <185_head-training clone> --net 32                 # Kaggle: full build

Same idea as headmodel_75map/ of fernandonpa/185_head-training (every electrode of the smaller net -> a sensor of the large net):
  targets    E1..En of MNE's GSN-HydroCel-<n> (Cz is the reference of the 32 net, not a recorded channel)
  candidates E1..E256 of GSN-HydroCel-256; both sets in the MNE head frame, from anatomy/pool_testnets.npz and pool_256.npz
  rule       one-to-one, minimum sum of squared straight-line distances (Hungarian); stop if any pair is over 20 mm
  leadfield  the chosen rows of the 256 net's raw leadfield, average-referenced over the chosen sensors

The full build writes into <repo>/anatomy: leadfield_<n>map_20k.mat, electrode_<n>map.mat and leadfield_<n>map_20k_free.npz (free
orientation, needed by the sLORETA reference; computed with MNE and checked against the pool rows), and registers the profile
"<n>map" in the clone's kaggle_185/ scripts. These files are generated, never committed.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
MAX_MM = 20.0


def rereference(raw):
    return raw - raw.mean(axis=0, keepdims=True)


def topography_corr(a, b):
    a, b = rereference(a), rereference(b)
    return (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0))


def select(repo, n):
    pool = np.load(repo / "anatomy/pool_256.npz")
    nets = np.load(repo / "anatomy/pool_testnets.npz")
    names, pos, raw = [str(x) for x in pool["names"]], pool["pos_mm"], pool["raw"].astype(float)
    targets, t_pos, t_raw = [str(x) for x in nets[f"names_{n}"]], nets[f"pos_mm_{n}"], nets[f"raw_{n}"].astype(float)
    if targets != [f"E{i}" for i in range(1, n + 1)] or names != [f"E{i}" for i in range(1, 257)]:
        sys.exit("HARD STOP: unexpected electrode names in the pool files")
    d = np.linalg.norm(t_pos[:, None] - pos[None], axis=2)
    rows, idx = linear_sum_assignment(d ** 2)
    dist = d[rows, idx]
    if len(set(idx)) != n or dist.max() > MAX_MM:
        sys.exit(f"HARD STOP: {n}-net mapping has a pair at {dist.max():.1f} mm (limit {MAX_MM:g})")
    fwd = rereference(raw[idx])
    corr = topography_corr(t_raw, raw[idx])
    n185 = {str(e["labels"]) for e in loadmat(str(repo / "anatomy/electrode_185.mat"), simplify_cells=True)["eloc185"]}
    summary = {
        "net": f"GSN-HydroCel-{n}", "candidates": "GSN-HydroCel-256", "n_electrodes": n, "leadfield_shape": list(fwd.shape),
        "distance_mm": {"mean": round(float(dist.mean()), 2), "median": round(float(np.median(dist)), 2), "max": round(float(dist.max()), 2)},
        "region_topography_corr_vs_real_net": {"median": round(float(np.median(corr)), 4), "min": round(float(corr.min()), 4)},
        "rank": int(np.linalg.matrix_rank(fwd)), "n_in_ccepcoreg_185": sum(names[j] in n185 for j in idx),
        "not_in_ccepcoreg_185": [names[j] for j in idx if names[j] not in n185],
    }
    if summary["rank"] != n - 1:
        sys.exit(f"HARD STOP: rank {summary['rank']}, expected {n - 1}")
    table = [{"order": k + 1, "net_electrode": targets[k], "sensor_256": names[j], "distance_mm": f"{dist[k]:.2f}",
              "in_ccepcoreg_185": int(names[j] in n185)} for k, j in enumerate(idx)]
    return [names[j] for j in idx], pos[idx], raw[idx], fwd, table, summary


def free_leadfield(repo, sensors, raw):
    """Free-orientation vertex leadfield for sLORETA; its constrained version must reproduce the pool rows."""
    import mne
    sys.path.insert(0, str(repo / "headmodel_185"))
    import headmodel_185 as H
    mne.set_log_level("ERROR")
    info = H.make_info(sensors, "GSN-HydroCel-256")
    src, bem, trans = H.make_bem_and_src()
    fwd = mne.make_forward_solution(info, trans=trans, src=src, bem=bem, eeg=True, n_jobs=1, verbose=0)
    fixed = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=0)
    free = mne.convert_forward_solution(fwd, surf_ori=False, force_fixed=False, verbose=0)["sol"]["data"]
    rebuilt = H.sum_by_region(np.asarray(fixed["sol"]["data"], float), H.region_mapping(repo))
    rel = float(np.abs(rebuilt - raw).max() / np.abs(raw).max())
    if rel > 1e-3:
        sys.exit(f"HARD STOP: rebuilt forward model differs from the pool rows (relative {rel:.1e})")
    normals = np.vstack([s["nn"][s["vertno"]] for s in fixed["src"]])
    return np.asarray(free, np.float32), normals.astype(np.float32), rel


def replace_once(path, old, new):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        sys.exit(f"HARD STOP: expected one '{old}' in {path.name}, found {text.count(old)}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def register_profile(repo, key, n, leadfield, electrodes, note, ref_note=None):
    """Add the profile to the clone's helper scripts. ref_note is given only for leadfields that are not average-referenced."""
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()  # noqa: E731
    scripts = repo / "kaggle_185"
    replace_once(scripts / "config_185.py", "_PROFILES = {\n", "_PROFILES = {\n" + f'    "{key}": dict(leadfield="{leadfield.name}", '
                 f'electrodes="{electrodes.name}", eloc_key="eloc{key}", n={n}, noise="realistic_noise.mat"),\n')
    # The .mat header holds a timestamp, so the md5 is of this build; shape, rank, reference and order are checked by content.
    line = f'    "{key}": dict(leadfield="{md5(leadfield)}", electrodes="{md5(electrodes)}", avg_ref={ref_note is None}),\n'
    path = scripts / "check_config_185.py"
    start = next(x for x in path.read_text(encoding="utf-8").splitlines(True) if x.startswith("EXPECTED_MD5 = {"))
    replace_once(path, start, start + line)
    # titles and notes of the result files; without the first one the summary would say "185-electrode"
    replace_once(scripts / "analyze_185.py", "n_el = {", f'n_el = {{"{key}": {n}, ')
    replace_once(scripts / "package_results_185.py", "channel_note={", f'channel_note={{"{key}": "{note}", ')
    if ref_note:
        replace_once(scripts / "package_results_185.py", 'fmt["ref_note"] = {', f'fmt["ref_note"] = {{"{key}": "{ref_note}", ')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--net", type=int, choices=[32, 128], required=True)
    p.add_argument("--select_only", action="store_true", help="only write the mapping table and summary to outputs/")
    p.add_argument("--expect", type=Path, help="mapping CSV the selection must reproduce")
    a = p.parse_args()
    n, repo = a.net, a.repo.resolve()
    sensors, pos, raw, fwd, table, summary = select(repo, n)
    print(json.dumps(summary, indent=2))
    if a.expect:
        expected = [r["sensor_256"] for r in csv.DictReader(a.expect.open())]
        if expected != sensors:
            sys.exit("HARD STOP: the mapping differs from the committed table")
        print("mapping matches the committed table")
    if a.select_only:
        out = HERE / "outputs"
        with (out / f"mapping_{n}map.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, table[0].keys(), lineterminator="\n"); w.writeheader(); w.writerows(table)
        (out / f"summary_{n}map.json").write_text(json.dumps(summary, indent=2) + "\n")
        return
    free, normals, rel = free_leadfield(repo, sensors, raw)
    print(f"rebuilt forward model vs pool rows: max relative difference {rel:.1e}")
    anatomy = repo / "anatomy"
    leadfield, electrodes = anatomy / f"leadfield_{n}map_20k.mat", anatomy / f"electrode_{n}map.mat"
    savemat(leadfield, dict(fwd=fwd, G=fwd, fwd_raw=raw, ch_names=np.array(sensors, dtype=object),
                            net_labels=np.array([r["net_electrode"] for r in table], dtype=object)))
    savemat(electrodes, {f"eloc{n}map": np.array([dict(labels=s, X=float(x), Y=float(y), Z=float(z))
                                                 for s, (x, y, z) in zip(sensors, pos)], dtype=object)})
    np.savez_compressed(anatomy / f"leadfield_{n}map_20k_free.npz", lfd_free=free, ori=normals)
    register_profile(repo, f"{n}map", n, leadfield, electrodes, f"= the {n} sensors of the 256-sensor HydroCel net mapped from the "
                     f"standard {n}-electrode net, in the order of that net")
    print(f"profile {n}map ready")


if __name__ == "__main__":
    main()
