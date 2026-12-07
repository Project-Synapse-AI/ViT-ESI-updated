"""Builds kaggle_185/Baselines_1DCNN_LSTM_185_pipeline_kaggle.ipynb from DeepSIF_185_pipeline_kaggle.ipynb (same pipeline, same data, same test; model selected by MODEL in the settings cell)."""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
nb = json.load(open(H / "DeepSIF_185_pipeline_kaggle.ipynb", encoding="utf8"))
S = lambda c: "".join(c["source"])  # noqa: E731


def setsrc(i, text):
    nb["cells"][i]["source"] = text.splitlines(True)


def rep(i, old, new, count=1):
    t = S(nb["cells"][i])
    assert old in t, (i, old)
    setsrc(i, t.replace(old, new, count))


# ---- 0: introduction
setsrc(0, """# 1D-CNN and LSTM baselines with 185 electrodes on Kaggle -- generate the SAME data (SEREEGA) -> train -> test -> package, fully automatic

Trains the two other baselines of the thesis, the **1D-CNN** (`models/cnn_1d.py`, 2 layers: Conv1d 185 -> 4096, kernel 5, + linear 4096 -> 994) and the **LSTM** of Hecker et al. 2022
(`models/lstm.py`, 2 layers, bidirectional, hidden 85), with the previous team's `main_train.py` on the **same simulated 185-electrode dataset** as the ViT-ESI and DeepSIF notebooks,
and tests them on the **same held-out test set** with the same `eval.py` and metrics, so all four models can be compared directly.

**One model per run.** Set `MODEL = "1DCNN"` or `MODEL = "LSTM"` in the settings cell. Each run takes about 6 h on T4 x2 (the training is limited by the CPU data loading, not by the network), so the two
models do **not** fit into one 12-hour Kaggle session: run the notebook twice (*Save Version -> Save & Run All (Commit)*, once per model). The data generation is deterministic (same seeds), so both runs use identical data.

**Before running** (Settings panel, right side): **Accelerator -> GPU T4 x2**, **Internet -> On**. No dataset has to be attached.

| Step | What happens | Files written (in `results_185_<model>/`) |
|------|--------------|-------------------------------------------|
| 1 | clone the repo, install packages, check the configuration, record the environment | `run_manifest.json`, `logs/` |
| 2 | generate **N_TRAIN training + N_TEST test** samples (default 8000 + 2000, seeds 0 / 1; 185-electrode leadfield, the previous team's SEREEGA parameters) and verify them | `logs/data_manifest.json` (with fingerprints) |
| 3 | train the model on **both T4 GPUs**, 100 epochs; every step/epoch is logged; the model is saved after every epoch (the same file is overwritten) | `training/` |
| 4 | test on the generated test set with the team's `eval.py` (LE, AUC, nMSE, PSNR, time error) | `test/` |
| 5 | figures + summary report | `figures/`, `SUMMARY.md` |
| 6 | zip everything (never the data) | **`/kaggle/working/results_185_<model>.zip`** |

Settings follow the previous team's `main_train.py`: Adam lr 1e-3, cosine loss, 100 epochs, 80 % / 20 % train / validation split, linear scaling, white noise at `EEG_SNR` dB, 1D-CNN `-inter_layer 4096 -kernel_size 5`,
LSTM hidden size 85 with gradient clipping 1 (set automatically by `main_train.py`). Training batch: 32 per GPU (global 64), 32-bit precision, as in the latest DeepSIF 185 runs.
`EEG_SNR = 10` and 8000 training samples match the final ViT-ESI / DeepSIF models; set `EEG_SNR = 5` (and `N_TRAIN = 6000`) for the previous team's original setting. `QUICK_TEST = True` gives a short dry run.

**Configuration of this notebook (checked automatically in step 1 by `check_config_185.py`)**: the 185 electrodes of the ccepcoreg validation data, in the order of `electrodes_185.csv`;
leadfield `anatomy/leadfield_185_20k.mat` (185 x 994, average-referenced, as the validation data); 994 regions of `fs_cortex_20k_region_mapping.mat`; SEREEGA data of the previous team's parameters
(500 samples at 1000 Hz, 1-4 patches). **Sizes and seeds**: change `N_TRAIN`, `N_TEST`, `SEED_TRAIN`, `SEED_TEST` in the settings cell; to compare with a ViT-ESI / DeepSIF run use its sizes and seeds.
""")

# ---- 1: settings
setsrc(1, '''# ============================ settings ============================
REPO_URL = "https://github.com/fernandonpa/185_head-training.git"
BRANCH = "main"

MODEL = "1DCNN"             # <<< CHOOSE: "1DCNN" or "LSTM"  (one model per run, ~6 h each on T4 x2; see the introduction)
QUICK_TEST = False          # True: tiny dry run of the whole pipeline (60 train / 20 test samples, 2 epochs)

# data: must be identical to the ViT-ESI / DeepSIF 185 runs you compare with (same sizes and seeds)
N_TRAIN = 8000                              # <<< CHANGE HERE: number of training samples to generate (8000 = the final ViT-ESI / DeepSIF models; the previous team used 6000)
N_TEST = 2000                               # <<< CHANGE HERE: number of test samples to generate (a separate draw)
SEED_TRAIN, SEED_TEST = 0, 1                # <<< CHANGE HERE if needed: seeds of the two draws
if QUICK_TEST:
    N_TRAIN, N_TEST = 60, 20
EXPECTED_FINGERPRINT = {"train": None, "test": None}   # optional: paste md_sha256 values from another run's logs/data_manifest.json to assert that the data are identical

# training
N_EPOCHS = 2 if QUICK_TEST else 100
GLOBAL_BATCH_SIZE, PRECISION = 64, "32-true"           # 32 per GPU x 2 GPUs, as in the latest DeepSIF-185 runs (the LSTM needs 32-bit)
if QUICK_TEST:
    GLOBAL_BATCH_SIZE = 4
NUM_WORKERS = 4             # data-loading workers per GPU process (the training speed is limited by this)
EEG_SNR = 10                # dB, white noise added during training/testing (10 = final models; the previous team used 5)
PER_VALID = 0.2             # validation share of the training set (team: 0.2)
INTER_LAYER, KERNEL_SIZE = 4096, 5          # 1D-CNN only (team: 4096 / 5)
EVAL_WEIGHTS = "best_val"   # model used for the test: "best_val" (lowest validation loss) or "last" (final epoch)
RESUME = False              # True: continue from results_185_<model>/training/last.ckpt (same session only)
# ==================================================================
assert MODEL in ("1DCNN", "LSTM"), MODEL
''')

# ---- 2: paths / names
t = S(nb["cells"][2])
t = t.replace('DATA_ROOT = TEMP / "data_185_deepsif"\nRESULTS = WORK / "results_185_deepsif"',
              'TAG = MODEL.lower()\nDATA_ROOT = TEMP / f"data_185_{TAG}"\nRESULTS = WORK / f"results_185_{TAG}"')
t = t.replace("results_185_deepsif/logs", "results_185_<model>/logs")
setsrc(2, t)

# ---- 4: environment / manifest
t = S(nb["cells"][4])
t = t.replace('model="DeepSIF"', 'model=MODEL')
t = t.replace("QUICK_TEST=QUICK_TEST, SETTINGS=SETTINGS,", "MODEL=MODEL, QUICK_TEST=QUICK_TEST,")
t = t.replace('EVAL_WEIGHTS=EVAL_WEIGHTS, deepsif_temporal_input_size=500, rnn_layers=3, optimizer="Adam lr 1e-3", loss="cosine"),',
              'EVAL_WEIGHTS=EVAL_WEIGHTS, INTER_LAYER=INTER_LAYER, KERNEL_SIZE=KERNEL_SIZE, lstm_hidden=85, optimizer="Adam lr 1e-3", loss="cosine"),')
assert "SETTINGS" not in t and "deepsif" not in t.lower(), "leftover"
t += '''
# pre-flight: the cloned team's main_train.py must know the arguments used below (stop now instead of after data generation)
mt = (REPO_DIR / "model_training" / "main_train.py").read_text()
for flag in ("-num_workers", "-precision", "-inter_layer", "-kernel_size", '"1DCNN"', '"LSTM"'):
    assert flag in mt, f"main_train.py in the cloned repository does not support {flag}: push the current version of the repository"
'''
setsrc(4, t)

# ---- 10: training command
t = S(nb["cells"][10])
t = t.replace("precision={PRECISION}, settings={SETTINGS}", "precision={PRECISION}, model={MODEL}")
t = t.replace('''    "-model", "DEEPSIF", "-to_load"''', '''    "-model", MODEL, "-to_load"''')
t = t.replace('''    "-deepsif_temporal_input_size", 500, "-leadfield_mat", LEADFIELD,''', '''    "-leadfield_mat", LEADFIELD,''')
t = t.replace('''    "-simu_folder", simu / TRAIN_NAME, "-n_epochs", N_EPOCHS]''', '''    "-simu_folder", simu / TRAIN_NAME, "-n_epochs", N_EPOCHS]
if MODEL == "1DCNN":
    train_cmd += ["-inter_layer", INTER_LAYER, "-kernel_size", KERNEL_SIZE]''')
assert "DEEPSIF" not in t
setsrc(10, t)

# ---- 13: test
t = S(nb["cells"][13])
t = t.replace('glob("**/trained_models/DEEPSIF_model.pt")', 'glob(f"**/trained_models/{MODEL}_model.pt")')
t = t.replace("the team's trained_models/DEEPSIF_model.pt was not found", "the team's trained_models/{MODEL}_model.pt was not found").replace('assert cands, "the team', 'assert cands, f"the team')
t = t.replace('''"-train_run_dir", TRAIN_RUN_DIR, "-ckpt_path", f"deep_sif:{WEIGHTS}", "-mets", "deep_sif"]''',
              '''"-train_run_dir", TRAIN_RUN_DIR, "-ckpt_path", f"{METHOD}:{WEIGHTS}", "-mets", METHOD, "-inter_layer", INTER_LAYER, "-kernel_size", KERNEL_SIZE]''')
t = t.replace('print(json.dumps(json.load(open(TEST_REC / "test_summary.json"))["deep_sif"], indent=1)[:1800])', 'print(json.dumps(json.load(open(TEST_REC / "test_summary.json"))[METHOD], indent=1)[:1800])')
t = t.replace("t0 = time.time()\n", 't0 = time.time()\nMETHOD = {"1DCNN": "cnn_1d", "LSTM": "lstm"}[MODEL]          # method name used by the team\'s eval.py\n', 1)
assert "deep_sif" not in t.replace("METHOD", "")
setsrc(13, t)

# ---- 15: analysis
t = S(nb["cells"][15]).replace('"--label", "DeepSIF"', '"--label", {"1DCNN": "1D-CNN", "LSTM": "LSTM"}[MODEL]')
setsrc(15, t)

# ---- 17: package
t = S(nb["cells"][17])
t = t.replace('ZIP = WORK / "results_185_deepsif.zip"', 'ZIP = WORK / f"results_185_{TAG}.zip"')
t = t.replace('"--model", "deepsif", "--no_last_ckpt"', '"--model", {"1DCNN": "cnn1d", "LSTM": "lstm"}[MODEL]')
setsrc(17, t)

# headings
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "markdown" and i > 0:
        t = S(c).replace("Train DeepSIF on both GPUs", "Train the selected model on both GPUs")
        setsrc(i, t)

# the data-generation cell and the rest use only TRAIN_NAME / DATA_ROOT; the sample figure is unchanged
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
left = [i for i, c in enumerate(nb["cells"]) if any(k in S(c) for k in ("DeepSIF", "DEEPSIF", "deepsif", "SETTINGS"))]
print("cells still mentioning DeepSIF/SETTINGS:", left)
json.dump(nb, open(H / "Baselines_1DCNN_LSTM_185_pipeline_kaggle.ipynb", "w", encoding="utf8"), indent=1)
