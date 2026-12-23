"""Generate M2-R masks using only the published DeepSIF region-growing section."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.sparse.csgraph import connected_components, shortest_path

REV = "03ccfd7525dcd74248af7787e78c5c21f4fbf143"
SEED = 20261223


def candidates(repo, centers, out):
    # Read pinned source as data, then run the original region loop and helpers only.
    source = subprocess.check_output(["git", "-C", repo, "show",
                                      REV + ":forward/generate_sythetic_source.m"]).decode()
    loop = source[source.index("selected_region_all = cell"):source.index("%% ======== Get Region Center")]
    loop = loop.replace("for i=1:994", "for i=centers", 1)
    script = f"""function grow()
load('anatomy/fs_cortex_20k_inflated.mat','centre');
load('anatomy/fs_cortex_20k_region_mapping.mat','nbs');
NAN_NUMBER=15213; MAX_SIZE=70;
centers=[{' '.join(str(i+1) for i in centers)}];
rng({SEED},'twister');
{loop}
point_05=randi([40,60]);
save('-mat7-binary','candidates.mat','selected_region_all','point_05');
end
""" + source[source.index("function v = get_direction"):]
    # Run with repository anatomy, writing all products into the results directory.
    relative = out.resolve().relative_to(Path.cwd()).as_posix()
    command = f"addpath('{relative}'); grow();"
    (out / "grow.m").write_text(script.replace("'candidates.mat'", f"'{relative}/candidates.mat'"),
                                 encoding="utf-8")
    subprocess.run(["wsl.exe", "-e", "octave", "-qf", "--eval", command], check=True)
    return loadmat(out / "candidates.mat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    old = json.loads(args.baseline.read_bytes())
    centers = [c["center"] for c in old["clips"]]
    assert len(set(centers)) == 12
    args.out.mkdir(exist_ok=False, parents=True)
    pool = candidates(args.repo, centers, args.out)
    atlas = loadmat("anatomy/fs_cortex_20k_region_mapping.mat")
    cortex = loadmat("anatomy/fs_cortex_20k.mat")
    dist = loadmat("anatomy/dis_matrix_fs_20k.mat")["raw_dis_matrix"]
    adj = np.zeros((994,994), bool)
    for i, row in enumerate(atlas["nbs"][0]):
        adj[i, row.ravel().astype(int)-1] = True
    hops = shortest_path(adj, directed=False, unweighted=True)
    hemis = [set(atlas["rm"].ravel()[cortex[k].ravel().astype(int)-1]) for k in ("left_ind","right_ind")]
    rng = np.random.default_rng(SEED)
    options = []
    for center in centers:
        rows = pool["selected_region_all"][center,0]
        valid = []
        for idx in rng.permutation(len(rows)):
            q = rows[idx]
            q = q[q != 15213].astype(int)
            if (len(q) < 2 or q[0] != center or len(set(q)) != len(q)
                    or not any(set(q) <= side for side in hemis)
                    or connected_components(adj[np.ix_(q,q)], directed=False, return_labels=False) != 1):
                continue
            valid.append(dict(center=center, candidate=int(idx), patch=q.tolist(), size=len(q),
                              max_hops=int(hops[center,q].max()), radius_mm=float(dist[center,q].max())))
        print(center,len(valid),len(rows),sorted(set(r['size'] for r in valid)))
        options.append(valid)
    patches = [None]*12
    for case in old["cases"]:
        if len(case["clip_indices"]) == 2:
            a,b = case["clip_indices"]
            patches[a],patches[b] = next((x,y) for x in options[a] for y in options[b]
                                         if set(x["patch"]).isdisjoint(y["patch"]))
    report = dict(seed=SEED, revision=REV, half_mm=int(pool["point_05"].item()), patches=patches)
    (args.out / "geometry.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
