"""Build the 32map and 128map ViT-ESI notebooks from the team's 75map notebook.

    python kaggle_netmap/make_notebooks_netmap.py --repo <185_head-training clone at SOURCE_COMMIT>

Source: kaggle_75_final/ViTESI_75map_broadband_newmetrics_kaggle.ipynb (the model of the 22 December reports). Only the electrode set
changes. Data settings, training, metrics and figures are the source notebook's own code. The clone is pinned to SOURCE_COMMIT.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE_COMMIT = "0a7a09a3139bb78f75014f1199ea875b08434546"
SOURCE = "kaggle_75_final/ViTESI_75map_broadband_newmetrics_kaggle.ipynb"
SIZED_FILES = ("esi_eval_final.py", "eval_thdata_final.py", "sloreta_th.py")  # these hard-code 75 channels


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old[:80], text.count(old))
    return text.replace(old, new)


def intro(n, s):
    d, c = s["distance_mm"], s["region_topography_corr_vs_real_net"]
    return f"""# ViT-ESI with the standard {n}-electrode net, mapped onto the 256-sensor HydroCel net

**Before running:** Accelerator -> **GPU T4 x2**, Internet -> **On**, and Add Input -> `praneethanjana/th-deepsif-validation-data` (only step 5 needs it; without it step 5 is skipped with a warning). Set `QUICK_TEST = True` for a short dry run.

Same pipeline as the 75-electrode subset model of the 22 December reports (`{SOURCE}` of `fernandonpa/185_head-training`, commit `{SOURCE_COMMIT[:7]}`): broadband 1-300 Hz sources, training SNR drawn from 5-15 dB, 8000 training / 2000 test samples (seeds 0 / 1), 100 epochs, batch 32 per GPU x 2, 16-bit mixed precision, 20 % validation, the same metrics. **Only the electrodes change.**

**Electrodes:** each of the {n} electrodes of the standard net (GSN-HydroCel-{n}) is paired with one sensor of the 256 net. All {n} are kept: mean distance {d['mean']} mm, largest {d['max']} mm. The scalp maps of the 994 regions agree with the real {n} net (median correlation {c['median']}, lowest {c['min']}). Leadfield: {n} x 994, average-referenced, rank {s['rank']}. {s['n_in_ccepcoreg_185']} of the {n} sensors exist in the 185-channel stimulation data (ccepcoreg).

Results: `/kaggle/working/results_{n}map_bb300.zip`.
"""


def build(repo, n):
    key, old_env = f"{n}map", "75map"
    summary = json.loads((ROOT / f"headmodel_netmap/outputs/summary_{key}.json").read_text())
    mapping = (ROOT / f"headmodel_netmap/outputs/mapping_{key}.csv").read_text()
    builder = (ROOT / "headmodel_netmap/build_headmodel_netmap.py").read_text(encoding="utf-8")
    nb = json.loads((repo / SOURCE).read_text(encoding="utf-8"))
    cells = nb["cells"]
    text = ["".join(c["source"]) for c in cells]
    text[0] = intro(n, summary)
    text[1] = sub(text[1], 'BRANCH = "main"\n', f'BRANCH = "main"\nSOURCE_COMMIT = "{SOURCE_COMMIT}"   # pinned: the code of the 75-electrode subset model\n')
    # electrode profile
    text[2] = sub(text[2], "the 75 mapped sensors of the 257-sensor net (headmodel_75map/)", f"the standard {n} net mapped onto the 256 net")
    text[2] = text[2].replace(old_env, key).replace("results_75/", f"results_{key}/")
    # pinned clone, then build the head model inside it
    text[4] = sub(text[4], 'COMMIT = subprocess.check_output(', 'subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "-q", SOURCE_COMMIT], check=True)\nCOMMIT = subprocess.check_output(')
    text[4] = sub(text[4], 'LEADFIELD = REPO_DIR', f"""# head model of the mapped {n} net: built here, checked against the committed mapping and the 256-net leadfield
HM = TEMP / "headmodel_netmap"; HM.mkdir(exist_ok=True)
(HM / "build_headmodel_netmap.py").write_text({builder!r}, encoding="utf-8")
(HM / "mapping.csv").write_text({mapping!r}, encoding="utf-8")
run([sys.executable, HM / "build_headmodel_netmap.py", "--repo", REPO_DIR, "--net", {n}, "--expect", HM / "mapping.csv"], "headmodel.log")
shutil.copy(HM / "mapping.csv", RESULTS / "mapping_{key}.csv")
LEADFIELD = REPO_DIR""")
    text[4] = sub(text[4], ': push the new anatomy files of headmodel_75map/ to the repository', "")
    text[4] = text[4].replace(old_env, key)
    text[11] = sub(text[11], "75 mapped sensors", f"{n} mapped sensors")
    # evaluation files: channel count 75 -> n in the three files that hard-code it
    a = text[16].index("EMBEDDED_EVAL = {"); b = text[16].index("\n}\n", a) + 3
    space = {}
    exec(text[16][a:b], space)  # a dict literal of file texts
    files = space["EMBEDDED_EVAL"]
    for name in SIZED_FILES:
        assert re.search(r"\b75\b", files[name]), name
        files[name] = re.sub(r"\b75\b", str(n), files[name])
    text[16] = text[16][:a] + "EMBEDDED_EVAL = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in files.items()) + "}\n" + text[16][b:]
    text[16] = sub(text[16], 'MODEL = f"ViT-ESI 75map (', f'MODEL = f"ViT-ESI {key} (')
    for i, (c, t) in enumerate(zip(cells, text)):
        c["source"] = t.splitlines(True)
        if c["cell_type"] == "code":
            compile(t, f"cell {i}", "exec")
            c["outputs"], c["execution_count"] = [], None
            for line in t.splitlines():  # nothing may still point at a 75-electrode set, except inside the embedded texts
                assert len(line) > 1500 or not re.search(r"75map|leadfield_75|electrode_75", line), (i, line[:160])
    out = HERE / f"ViTESI_{key}_broadband_kaggle.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("written", out.name, len(cells), "cells")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True)
    repo = p.parse_args().repo.resolve()
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert head == SOURCE_COMMIT, f"clone is at {head}, expected {SOURCE_COMMIT}"
    for size in (32, 128):
        build(repo, size)
