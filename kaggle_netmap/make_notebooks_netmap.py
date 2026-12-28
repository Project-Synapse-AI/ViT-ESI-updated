"""Build the ViT-ESI and DeepSIF notebooks for other electrode sets from the team's 75map notebooks.

    python kaggle_netmap/make_notebooks_netmap.py --repo <185_head-training clone at SOURCE_COMMIT>

Electrode sets: 32map, 128map (headmodel_netmap/) and sub64, sub32, sub21, sub16 (headmodel_sub75/, as in the DeepSIF electrode study).
Sources: kaggle_75_final/{ViTESI,DeepSIF}_75map_broadband_newmetrics_kaggle.ipynb (the models of the 22 December reports). Only the
electrode set changes. Data settings, training, metrics and figures are the source notebooks' own code, pinned to SOURCE_COMMIT.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE_COMMIT = "0a7a09a3139bb78f75014f1199ea875b08434546"
MODELS = {"ViTESI": dict(label="ViT-ESI", precision="16-bit mixed", suffix=""),
          "DeepSIF": dict(label="DeepSIF", precision="32-bit", suffix="_deepsif")}
NETMAP = "headmodel_netmap/build_headmodel_netmap.py"
SIZED_FILES = ("esi_eval_final.py", "eval_thdata_final.py", "sloreta_th.py")  # these hard-code 75 channels


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old[:80], text.count(old))
    return text.replace(old, new)


def intro(m, key, n, electrodes):
    return f"""# {m['label']} with {n} electrodes (`{key}`), broadband pipeline

**Before running:** Accelerator -> **GPU T4 x2**, Internet -> **On**, and Add Input -> `praneethanjana/th-deepsif-validation-data` (only step 5 needs it; without it step 5 is skipped with a warning). Set `QUICK_TEST = True` for a short dry run.

Same pipeline as the 75-electrode {m['label']} of the 22 December reports (`{m['source']}` of `fernandonpa/185_head-training`, commit `{SOURCE_COMMIT[:7]}`): broadband 1-300 Hz sources, training SNR drawn from 5-15 dB, 8000 training / 2000 test samples (seeds 0 / 1), 100 epochs, batch 32 per GPU x 2, {m['precision']} precision, 20 % validation, the same metrics. **Only the electrodes change.**

{electrodes}

Results: `/kaggle/working/results_{key}_bb300{m['suffix']}.zip`.
"""


def netmap_set(n):
    s = json.loads((ROOT / f"headmodel_netmap/outputs/summary_{n}map.json").read_text())
    d, c = s["distance_mm"], s["region_topography_corr_vs_real_net"]
    table = f"headmodel_netmap/outputs/mapping_{n}map.csv"
    return dict(key=f"{n}map", n=n, short=f"the standard {n} net mapped onto the 256 net", plot=f"{n} mapped sensors", table=table, files=[NETMAP],
                args=["--net", n, "--expect", Path(table).name], electrodes=f"""**Electrodes:** each of the {n} electrodes of the standard net (GSN-HydroCel-{n}) is paired with one sensor of the 256 net. All {n} are kept: mean distance {d['mean']} mm, largest {d['max']} mm. The scalp maps of the 994 regions agree with the real {n} net (median correlation {c['median']}, lowest {c['min']}). Leadfield: {n} x 994, average-referenced, rank {s['rank']}. {s['n_in_ccepcoreg_185']} of the {n} sensors exist in the 185-channel stimulation data (ccepcoreg).""")


def sub75_set(n):
    key = f"sub{n}"
    return dict(key=key, n=n, short=f"{n} of the original 75 electrodes", plot=f"{n} of the 75 electrodes", table=f"headmodel_sub75/outputs/electrodes_{key}.csv",
                files=[NETMAP, "headmodel_sub75/build_headmodel_sub75.py"], args=["--set", key],
                electrodes=f"""**Electrodes:** {n} of the original 75 electrodes, taken as rows of the 75-electrode leadfield, with one network trained per set. This is the method of the DeepSIF electrode study (Rong et al., Clin Neurophysiol 2025, doi 10.1016/j.clinph.2025.04.009), which tested 75, 64, 32, 21 and 16 electrodes. The paper's exact electrode lists (its Supplementary Fig. S1) have not been compared with the list used here. Leadfield: {n} x 994, not average-referenced, like the 75.""")


def build(repo, model, e):
    m = dict(MODELS[model], source=f"kaggle_75_final/{model}_75map_broadband_newmetrics_kaggle.ipynb")
    key, n, old_env = e["key"], e["n"], "75map"
    nb = json.loads((repo / m["source"]).read_text(encoding="utf-8"))
    cells = nb["cells"]
    text = ["".join(c["source"]) for c in cells]
    text[0] = intro(m, key, n, e["electrodes"])
    text[1] = sub(text[1], 'BRANCH = "main"\n', f'BRANCH = "main"\nSOURCE_COMMIT = "{SOURCE_COMMIT}"   # pinned: the code of the 75-electrode subset model\n')
    # electrode profile
    text[2] = sub(text[2], "the 75 mapped sensors of the 257-sensor net (headmodel_75map/)", e["short"])
    text[2] = text[2].replace(old_env, key).replace("results_75/", f"results_{key}/")
    # pinned clone, then build the head model inside it
    text[4] = sub(text[4], 'COMMIT = subprocess.check_output(', 'subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "-q", SOURCE_COMMIT], check=True)\nCOMMIT = subprocess.check_output(')
    folder = [(Path(f).name, (ROOT / f).read_text(encoding="utf-8")) for f in [*e["files"], e["table"]]]
    writes = "".join(f"(HM / {f!r}).write_text({t!r}, encoding=\"utf-8\")\n" for f, t in folder)
    text[4] = sub(text[4], "LEADFIELD = REPO_DIR", f"""# head model of this electrode set: built here from the team's files, then checked by check_config_185.py
HM = TEMP / "headmodel"; HM.mkdir(exist_ok=True)
{writes}run([sys.executable, *{[Path(e["files"][-1]).name, *map(str, e["args"])]!r}, "--repo", REPO_DIR], "headmodel.log", cwd=HM)
shutil.copy(HM / {folder[-1][0]!r}, RESULTS / {folder[-1][0]!r})
LEADFIELD = REPO_DIR""")
    text[4] = sub(text[4], ': push the new anatomy files of headmodel_75map/ to the repository', "")
    text[4] = text[4].replace(old_env, key)
    text[11] = sub(text[11], "75 mapped sensors", e["plot"])
    # evaluation files: channel count 75 -> n in the three files that hard-code it
    a = text[16].index("EMBEDDED_EVAL = {"); b = text[16].index("\n}\n", a) + 3
    space = {}
    exec(text[16][a:b], space)  # a dict literal of file texts
    files = space["EMBEDDED_EVAL"]
    for name in SIZED_FILES:
        assert re.search(r"\b75\b", files[name]), name
        files[name] = re.sub(r"\b75\b", str(n), files[name])
    text[16] = text[16][:a] + "EMBEDDED_EVAL = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in files.items()) + "}\n" + text[16][b:]
    text[16] = sub(text[16], f'MODEL = f"{m["label"]} 75map (', f'MODEL = f"{m["label"]} {key} (')
    for i, (c, t) in enumerate(zip(cells, text)):
        c["source"] = t.splitlines(True)
        if c["cell_type"] == "code":
            compile(t, f"cell {i}", "exec")
            c["outputs"], c["execution_count"] = [], None
            for line in t.splitlines():  # nothing may still point at a 75-electrode set, except inside the embedded texts
                assert len(line) > 1500 or not re.search(r"75map|leadfield_75|electrode_75", line), (i, line[:160])
    out = HERE / f"{model}_{key}_broadband_kaggle.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("written", out.name, len(cells), "cells")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True)
    repo = p.parse_args().repo.resolve()
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert head == SOURCE_COMMIT, f"clone is at {head}, expected {SOURCE_COMMIT}"
    for model in MODELS:
        for electrode_set in [netmap_set(32), netmap_set(128), *map(sub75_set, (64, 32, 21, 16))]:
            build(repo, model, electrode_set)
