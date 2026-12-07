# Real-data validation on ccepcoreg (185 electrodes)

Checks whether the models trained on simulated EEG localise real evoked responses. The data are the **ccepcoreg**
cortico-cortical evoked potentials: a known cortical site is stimulated with a single pulse (the ground truth, in MNI mm) and the
scalp EEG (185 electrodes) is recorded. The methods are ViT-ESI (two seeds), DeepSIF, 1D-CNN, LSTM and sLORETA.

**Not in this repository:** the dataset, the trained checkpoints, the leadfield and every output. Paths are set with environment
variables (below); nothing is tied to one machine.

## Method

1. **Pre-processing** ([`ccepcoreg/preprocessing.py`](ccepcoreg/preprocessing.py)): average of all trials, zero-phase 4th-order
   Butterworth band-pass 1-20 Hz, crop -100...+399 ms (500 samples at 1 kHz), scale so that max |x| = 1. No baseline correction and
   no re-referencing (checked: with the band-pass they make no difference).
2. **Source activity** of every method: 994 regions x 500 samples (neural nets: forward pass + global-field-power scaling; sLORETA:
   MNE-style operator with SNR 3).
3. **Decision rule:** the region with the highest mean |activity| in the score window **36-60 ms** after the stimulus.
4. **Error:** distance in mm between the centre of that region and the stimulated MNI point. Chance level (about 77 mm) = the same
   predictions paired with the ground truth of runs of other patients.
5. **Quality levels** (from `manifest.csv`): `L1` all runs, `L2` good runs (242 runs, 36 patients; the main set), `L3` best runs.

## Result (L2, window 36-60 ms, models trained at 10 dB)

| Method | Mean error per run (mm) | Mean per patient (mm) | Within 20 mm |
|---|---|---|---|
| ViT-ESI seed 0 | 30.4 | 29.4 | 32 % |
| ViT-ESI seed 12 | 30.9 | 29.6 | 31 % |
| sLORETA | 33.2 | 32.7 | 24 % |
| DeepSIF | 33.4 | 33.2 | 30 % |
| 1D-CNN | 33.5 | 31.0 | 30 % |
| LSTM | 33.9 | 33.7 | 27 % |

Chance is about 77 mm. These numbers are what `run_validation --level L2` prints with the final checkpoints.

## Setup

```powershell
# from the repository root, with the repository requirements installed
$env:CCEPCOREG_DIR        = "D:\data\ccepcoreg-bids\ccepcoreg"      # downloaded BIDS release (derivatives/epochs/sub-*/eeg/...)
$env:VALIDATION_READY_DIR = "D:\data\ccepcoreg_185ch"               # output of build_dataset (manifest.csv, electrodes_185.csv)
$env:LEADFIELD_185        = "D:\data\leadfield_185_20k.mat"         # 185 x 994 regional leadfield, key "G" (see headmodel_185/)
$env:ESI_MODELS_DIR       = "D:\models_185"                         # the five checkpoints, names below
$env:RDV_OUT_DIR          = "D:\rdv_out"                            # optional, default real_data_validation/outputs/
```

`ESI_MODELS_DIR` must contain `vitesi_seed0.pt`, `vitesi_seed12.pt`, `deepsif.pt`, `cnn1d.pt`, `lstm.pt` (the `best_val_model.pt`
state dicts of the 185-electrode training runs, see [`kaggle_185/`](../kaggle_185/README.md)). Their names are set in
[`paths.py`](paths.py). The model classes come from `model_training/models`. The 185-electrode head model is built by
[`headmodel_185/`](../headmodel_185/README.md).

`ccepcoreg/build_dataset.py` turns the BIDS release into `manifest.csv` (which runs belong to which level, with the stimulated MNI
point) and `electrodes_185.csv` (the common 185-electrode montage). Only these two files are read by the validation scripts.

## Commands (run from the repository root)

| Command | What it does | Output (in `RDV_OUT_DIR`) |
|---|---|---|
| `python -m real_data_validation.run_validation --level L2` | main result table (all methods) | `validation/runs_L2.csv`, `summary_L2.csv` |
| `python -m real_data_validation.window_analysis --level L2 [--scan 24]` | error for six score windows (and sliding windows) | `windows/windows_L2.csv` |
| `python -m real_data_validation.shift_experiment --level L2` | recording moved later by 0/20/40/60 ms in the input | `shift/shift_L2.csv` |
| `python -m real_data_validation.mismatch_test [--deepsif --n 40]` | simulated data that differ from the training data in one property | `mismatch/mismatch_10dB*.csv` |
| `python -m real_data_validation.inference_time` | time per input, CPU and CUDA | `timing/timing.json` |

`--limit N` runs only the first N runs (smoke test). A full L2 run of all five methods takes about 4 minutes on a CPU.

## Layout

```
real_data_validation/
  paths.py              all paths (environment variables) and checkpoint names
  core.py               inference, sLORETA, brain geometry, error and chance-level helpers
  models.py             loads the five checkpoints and the leadfield
  evaluation.py         run list, ground truth, Evaluator (activity of every method)
  plotting.py           brain surface images of region scores
  ccepcoreg/            dataset tools, dataset builder, final pre-processing
  run_validation.py, window_analysis.py, shift_experiment.py, mismatch_test.py, inference_time.py
  tests/                tests that need no data (pre-processing, gfp_scaling equivalence)
```

## Tests

```powershell
python -m pytest real_data_validation/tests
```
