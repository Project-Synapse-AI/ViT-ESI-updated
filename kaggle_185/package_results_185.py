"""Collect everything needed for the local validation and further analysis into the results folder and zip it.

    python kaggle_185/package_results_185.py --results results_185 --zip results_185.zip

Adds to <results>:
  models/                best_val_model.pt, last_model.pt, last.ckpt (moved here from training/: the files overwritten each epoch), VIT_model.pt (the team's
                         own "lowest train loss" save, from main_train_output)
  reference/             leadfield_185_20k.mat, electrode_185.mat, sources_fsav_994.mat, region mapping, noise model (what the model was
                         trained with: needed to use/evaluate the model locally)
  README_RESULTS.md      what is inside and how to use it
  file_listing.csv       every file with size and sha256 (models)
The zip never contains the generated data.  Duplicates are left out of the zip: the team's `pl_checkpoints/` and `trained_models/` (the latter is copied to models/),
and with --no_last_ckpt also last.ckpt (needed only to resume training).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import time
import zipfile
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_185 as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

README = """# Results of the {n}-electrode {label} run (SEREEGA data, trained on Kaggle)

| Folder / file | Content |
|---------------|---------|
| `SUMMARY.md`, `figures/` | summary tables and plots (learning curves, test metrics, example predictions) |
| `run_manifest.json` | settings, environment, git commit, timings of the whole run |
| `logs/` | console logs of every step (data generation, training, test, analysis), `data_manifest.json`, `nvidia-smi` snapshots |
| `training/` | `training_epochs.csv` (per-epoch train/val loss, cosine similarity, validation localisation proxies, time, GPU memory), `training_steps.csv` (per step), `best_val.json`, `run_summary.json`, `fit_info.json`, `pl_csv/` |
| `test/` | `test_per_sample_metrics.csv` (every test sample with id, number of patches, LE, AUC, nMSE, PSNR, time error), `test_summary.json`, `test_predictions_sample.npz`, `eval_original/` |
| `models/best_val_model.pt` | **weights with the lowest validation loss (used for the test; use this for validation on real data)** |
| `models/last_model.pt`, `models/last.ckpt` | weights / full checkpoint of the final epoch (the only copies kept; overwritten after every epoch) |
| `models/{team_file}` | the team's own save (checkpoint with the lowest training loss) |
| `reference/` | leadfield ({n} x 994), electrode list, source positions, region mapping and noise model used for this model |
| `main_train_output/` | the team's own output tree (TensorBoard logs, `trained_models/`) |

## Using the model for the real-data validation (local machine)

Model: `{model_ctor}`,
weights = `models/best_val_model.pt` (a Lightning-module `state_dict`).
Input: `(batch, {n}, 500)`, channel order = `reference/{el_name}` ({channel_note}), {ref_note},
500 samples at **1000 Hz**, scaled by max-abs; output `(batch, 994, 500)` source activity for the 994 regions.
With the team's script (from `model_training/`):

    python predict/{real_script} <name> -real_data_dir <validation data folder> -leadfield_mat <results>/reference/{lf_name} \\
        -train_run_dir <any existing folder> -weights_path <results>/models/best_val_model.pt -n_times 500
"""
MODELS = {
    "vit": dict(label="ViT-ESI", team_file="VIT_model.pt", real_script="eval_real_vit.py",
                model_ctor="models.vit.EEGViTpl(num_sensor={n}, num_source=994, n_times=500, embed_dim=256, depth=6, num_heads=8, mlp_dim=512, dropout=0.1, optimizer=None, lr=1e-3, criterion=None)"),
    "cnn1d": dict(label="1D-CNN", team_file="1DCNN_model.pt", real_script="(none: use models.cnn_1d.CNN1Dpl as below)",
                  model_ctor="models.cnn_1d.CNN1Dpl(channels=[{n}, 4096, 994], kernel_size=5, bias=False, optimizer=None, lr=1e-3, criterion=None)"),
    "lstm": dict(label="LSTM", team_file="LSTM_model.pt", real_script="(none: use models.lstm.HeckerLSTMpl as below)",
                 model_ctor="models.lstm.HeckerLSTMpl(n_electrodes={n}, hidden_size=85, n_sources=994, bias=False, optimizer=None, lr=1e-3, criterion=None, mc_dropout_rate=0)"),
    "deepsif": dict(label="DeepSIF", team_file="DEEPSIF_model.pt", real_script="eval_real_deepsif.py",
                    model_ctor="models.deepsif.DeepSIFpl(num_sensor={n}, num_source=994, temporal_input_size=500, optimizer=None, lr=1e-3, criterion=None)"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--model", choices=sorted(MODELS), default="vit")
    ap.add_argument("--no_last_ckpt", action="store_true", help="leave last.ckpt (full checkpoint, only needed to resume; 3x the size of the weights) out of the zip")
    a = ap.parse_args()
    res = Path(a.results)
    (res / "models").mkdir(exist_ok=True)
    (res / "reference").mkdir(exist_ok=True)

    tr = res / "training"
    for name in ("best_val_model.pt", "last_model.pt", "last.ckpt"):          # moved (not copied): one copy only, in models/
        if (tr / name).exists():
            shutil.move(str(tr / name), str(res / "models" / name))
    cfg = MODELS[a.model]
    cand = sorted((res / "main_train_output").glob(f"**/trained_models/{cfg['team_file']}"))
    if cand:
        shutil.copy2(cand[-1], res / "models" / cfg["team_file"])
    for name in C.REFERENCE_FILES:
        if (REPO / "anatomy" / name).exists():
            shutil.copy2(REPO / "anatomy" / name, res / "reference" / name)
    fmt = dict(cfg, n=C.N_ELECTRODES, lf_name=C.LEADFIELD.name, el_name=C.ELECTRODES.name,
               channel_note={"75": "= electrode_75.mat: the original 75-channel 10-10 montage of the previous team (Fp1, F7, T7, T9, ...)", "185": "= electrodes_185.csv of the validation dataset", "256": "= the 256 channels E1..E256 of the coreg-spikes net (validation_ready/coregspikes/electrodes_256.csv)"}.get(C.PIPELINE, "= the 75 electrodes selected from the 185, in the order of the original 75-electrode montage; see ccepcoreg_75sub/electrodes_75sub.csv"))
    fmt["ref_note"] = {"75": "NOT re-referenced, exactly as the previous team trained (leadfield not average-referenced; the P2/P3 seizure data and the DeepSIF validation data are average-referenced, the model was found insensitive to this)"}.get(C.PIPELINE, "average-referenced")
    fmt["model_ctor"] = cfg["model_ctor"].format(n=C.N_ELECTRODES)
    (res / "README_RESULTS.md").write_text(README.format(**fmt))

    zpath = Path(a.zip)
    rows = ["path,size_bytes,sha256"]
    t0 = time.time()
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(res.rglob("*")):
            if not p.is_file() or p.suffix == ".tmp" or "pl_checkpoints" in p.parts or p.resolve() == zpath.resolve():
                continue
            if p.name == "file_listing.csv":                      # rewritten below
                continue
            if "trained_models" in p.parts:                       # duplicate of models/<team file>
                continue
            if a.no_last_ckpt and p.name == "last.ckpt":
                continue
            rel = p.relative_to(res)
            z.write(p, Path(res.name) / rel)
            rows.append(f"{rel.as_posix()},{p.stat().st_size},{sha256(p) if rel.parts[0] == 'models' else ''}")
        listing = res / "file_listing.csv"
        listing.write_text("\n".join(rows))
        z.write(listing, Path(res.name) / "file_listing.csv")
    print(f"zip: {zpath} ({zpath.stat().st_size / 2**20:.1f} MB, {len(rows) - 1} files, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
