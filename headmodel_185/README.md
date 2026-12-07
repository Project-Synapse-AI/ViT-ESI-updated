# headmodel_185

Builds the 185-electrode leadfield (`anatomy/leadfield_185_20k.mat`, 185 × 994) for the `ccepcoreg` montage (GSN-HydroCel-256 subset), following the recipe of
`model_training/utils/utils_headmodel.py::create_deepsif_based_headmodel` without importing or modifying it.

| Script | Purpose |
|--------|---------|
| `headmodel_185.py` | shared functions |
| `validate_method_vs_75ch.py` | compares our method with the team's 75-electrode leadfield on 72 shared electrodes |
| `build_headmodel_185.py` | builds `anatomy/leadfield_185_20k.mat` and `anatomy/electrode_185.mat` |
| `sanity_checks_185.py` | shape/order/reference, electrodes vs scalp, projection invariance, topographies, singular values |

Needs the MNE fsaverage template (`mne.datasets.fetch_fsaverage`) and `electrodes_185.csv`, which is written by `python -m real_data_validation.ccepcoreg.build_dataset` (folder given by `VALIDATION_READY_DIR`, default `experiments/data_experiments/validation_ready/ccepcoreg_185ch`). Run that step first.
`leadfield_185_20k.mat` keys: `fwd` and `G` (average-referenced), `fwd_raw`, `ch_names`.

## Noise (step 2)

| Script | Purpose |
|--------|---------|
| `noise_analysis_185.py` | measures the noise of the validation data (baseline of the averaged runs) and the training SNR it implies |
| `noise_185.py build / validate` | writes `anatomy/noise_model_185.mat` and `anatomy/realistic_noise_185.mat` (surrogate, 20 segments); checks the generator against the real statistics |

## Head model in short

fsaverage template, three-layer boundary element model (brain 0.33, skull 0.004125, scalp 0.33 S/m, the MNE defaults), 5120 triangles per layer.
185 electrodes: the channels of the GSN-HydroCel-256 net that exist, with the same names and order, in all 36 patients of the `ccepcoreg` data set; template positions, projected onto the scalp.
Average reference, leadfield rank 184. Source space: the 994 regions of the 20k-vertex fsaverage cortex used by the rest of the repository.

## Outputs and the repository

The scripts write to `headmodel_185/outputs/` (checks, figures, a vertex leadfield cache) and, for the final matrices, to `anatomy/`
(`leadfield_185_20k.mat`, `electrode_185.mat`, `noise_model_185.mat`, `realistic_noise_185.mat`). All of these are generated and ignored by git; the scripts rebuild them.
Writing to `anatomy/` adds new files only and does not change any existing file there.
