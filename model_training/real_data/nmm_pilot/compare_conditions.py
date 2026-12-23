"""Check that condition 0 generated alone equals condition 0 from a run with all three conditions."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("alone", type=Path, help="Region folder (a<ID>) generated with --conditions 0")
parser.add_argument("together", type=Path, help="Same region and seed, all conditions")
args = parser.parse_args()
region = int(args.alone.name[1:])


def same(relative, key):
    a, b = (loadmat(root / relative, variable_names=[key])[key] for root in (args.alone, args.together))
    if a.dtype != b.dtype or not np.array_equal(a, b):
        raise SystemExit(f"DIFFERENT: {relative} {key} max abs {np.abs(a - b).max() if a.shape == b.shape else 'shape'}")
    return a.shape


raw = f"source/raw_nmm/a{region}/mean_iter_0_a_iter_{region}"
for chunk in sorted((args.alone / raw).parent.glob("*_[0-9].mat")):
    print("raw", chunk.name, same(chunk.relative_to(args.alone), "data"))
print("500 Hz", same(raw + "_ds.mat", "all_data"), same(raw + "_ds.mat", "all_time"))
info = f"source/nmm_fresh/clip_info/iter0/iter_0_i_{region}.mat"
print("spike times", same(info, "spike_time"), loadmat(args.alone / info)["spike_time"].ravel())
count = int(loadmat(args.alone / info)["num_spike"].item())
for k in range(1, count + 1):
    print("clip", k, same(f"source/nmm_fresh/a{region}/nmm_{k}.mat", "data"))
if (args.together / "manifest.json").exists():
    a, b = (json.loads((root / "manifest.json").read_text()) for root in (args.alone, args.together))
    strip = lambda m: [{k: v for k, v in c.items() if k != "sha256"} for c in m["clips"] if c["condition"] == 0]
    assert [s for s in b["condition_seeds"] if s["condition"] == 0] == a["condition_seeds"] and strip(a) == strip(b)
    print("seeds and clip records match")
if not count:
    raise SystemExit("No clip in this run, so clip equality was not tested")
print("IDENTICAL")
