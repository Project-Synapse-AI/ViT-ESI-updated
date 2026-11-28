# Exploratory P2/P3 evaluation protocol

Use the six windows pinned by [#22](https://github.com/Project-Synapse-AI/ViT-ESI-updated/issues/22). Keep each 500-sample window separate and use the released column order. Transpose `data` to channel-first and divide each window by its maximum absolute value. This follows the inherited ViTESI real-data input scaling. Use those normalized samples for every method. An average-reference projection inside the sLORETA inverse applies to both EEG and lead field as specified in #23. Apply no additional filtering, padding, resampling, rereferencing of learned-model inputs or output GFP scaling.

Choose the region with the largest RMS output over all 500 samples. Ties go to the smallest zero-based region ID. Compute the Euclidean distance from that region's patient-surface centroid to the equally weighted mean of that patient's resection-region centroids. Record resection membership and the within-patient mean distance and membership count. The Curry surfaces use the millimetre scale documented by #22.

The exploratory protocol uses the assumed native montage from the frozen manifest. The Table 5.6 replay remains unverified pending the original historical inputs and scoring artifacts.

## Run ViTESI

From the repository root, with the project environment active and the pinned DeepSIF checkout available:

```powershell
python -m model_training.real_data.run_vitesi --deepsif-root $deepsifRoot --checkpoint $validationWeights --out model_training/results/real_data/vitesi-smoke --smoke
python -m model_training.real_data.run_vitesi --deepsif-root $deepsifRoot --checkpoint $validationWeights --out model_training/results/real_data/vitesi
```

Set `$deepsifRoot` to the [pinned DeepSIF checkout](p2_p3_ictal_v1.json) and `$validationWeights` to the #4 validation-loss export. The runner requires CUDA and verifies the full checkpoint SHA-256. The output directory must be new. It contains only `per_window.csv`, `per_patient.csv` and `run_manifest.json`.

## Score another estimator

Import `load_dataset` and `write_results` from `model_training.real_data.ictal_evaluator`. Run your estimator using the returned `dataset.windows`, keyed by `(patient_id, window_id)`. Pass a dictionary with the same keys and one finite, nonzero real prediction array shaped `(994, 500)` per key. Supply the estimator's verified atlas SHA-256 and its actual ordered zero-based IDs. The scorer checks these declarations, but the caller must establish what each model output row means. Record the method-specific checkpoint or inverse settings, verified input compatibility and software versions in `method_details`. The common preprocessing and centroid calculation are applied by the shared evaluator. Raw EEG and prediction arrays stay local.
