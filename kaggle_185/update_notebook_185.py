"""One-off update of kaggle_185/ViTESI_185_pipeline_kaggle.ipynb (idempotent): editable sizes / seeds, explicit profile, configuration-check cell, configuration paragraph in the introduction."""
import json
from pathlib import Path

P = Path(__file__).resolve().parent / "ViTESI_185_pipeline_kaggle.ipynb"
nb = json.load(open(P, encoding="utf8"))
src = lambda c: "".join(c["source"])  # noqa: E731
OLD = "N_TRAIN, N_TEST = (60, 20) if QUICK_TEST else (6000, 2000)      # samples generated with SEREEGA\nSEED_TRAIN, SEED_TEST = 0, 1                                      # different seeds -> independent random draws\n"
NEW = ("N_TRAIN = 6000                              # <<< CHANGE HERE: number of training samples to generate (SEREEGA; 6000 = the previous team's size)\n"
       "N_TEST = 2000                               # <<< CHANGE HERE: number of test samples to generate (a separate draw; 2000 = the previous team's size)\n"
       "SEED_TRAIN, SEED_TEST = 0, 1                # <<< CHANGE HERE if needed: seeds of the two draws (different seeds -> independent random draws)\n"
       "if QUICK_TEST:\n    N_TRAIN, N_TEST = 60, 20\n")
changed = []
for i, c in enumerate(nb["cells"]):
    t = src(c)
    if c["cell_type"] == "code" and OLD in t:
        t = t.replace(OLD, NEW, 1); changed.append(f"sizes@{i}")
    if c["cell_type"] == "code" and 'from pathlib import Path\n\nWORK = Path("/kaggle/working")' in t and 'os.environ["ESI_PIPELINE"]' not in t:
        t = t.replace('from pathlib import Path\n\nWORK = Path("/kaggle/working")', 'from pathlib import Path\n\nos.environ["ESI_PIPELINE"] = "185"          # electrode configuration of the shared helper scripts (kaggle_185/config_185.py): the 185 ccepcoreg electrodes\n\nWORK = Path("/kaggle/working")', 1); changed.append(f"profile@{i}")
    if i == 0 and "Configuration of this notebook" not in t:
        t += ("\n\n**Configuration of this notebook (checked automatically in step 1 by `check_config_185.py`)**: the 185 electrodes of the ccepcoreg validation data, in the order of `electrodes_185.csv` (positions: MNE `GSN-HydroCel-256` template, subset); "
              "leadfield `anatomy/leadfield_185_20k.mat` (185 x 994: fsaverage ico5 pial source space, 3-layer BEM 0.33 / 0.004125 / 0.33 S/m, constrained orientation, region = sum of its vertices, **average-referenced**, as the validation data); "
              "994 regions of `fs_cortex_20k_region_mapping.mat`; SEREEGA data of the previous team's parameters (500 samples at 1000 Hz, 1-4 patches, white noise 5 dB at training). "
              "**Sizes and seeds**: change `N_TRAIN`, `N_TEST`, `SEED_TRAIN`, `SEED_TEST` in the settings cell.")
        c["source"] = t.splitlines(True); changed.append("intro")
        continue
    c["source"] = t.splitlines(True)
# configuration-check cell after the cell that clones the repository and loads the leadfield path
if not any(c["cell_type"] == "code" and "check_config_185.py" in src(c) for c in nb["cells"]):
    idx = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "LEADFIELD = REPO_DIR" in src(c))
    cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": ('# configuration check: leadfield, electrode list / order, region map and source positions are verified (md5, shape, average reference, rank, names) BEFORE anything is generated or trained\n'
                       'run([sys.executable, REPO_DIR / "kaggle_185" / "check_config_185.py"], "config_check.log", cwd=REPO_DIR)').splitlines(True)}
    nb["cells"].insert(idx + 1, cell); changed.append(f"check@{idx + 1}")
json.dump(nb, open(P, "w", encoding="utf8"), indent=1)
print("changed:", changed)
