# BrainForge P2/P3 input audit

[Issue #22](https://github.com/Project-Synapse-AI/ViT-ESI-updated/issues/22) · [Frozen input manifest](p2_p3_ictal_v1.json)

## Decision

Use the six released DeepSIF ictal windows for the exploratory comparison in #24 and #25. An exact Table 5.6 replay remains unresolved. The thesis describes **interictal** recordings. The public interictal release provides a single 75-channel map per patient, and the time series recovered from BrainForge's branch are the released **ictal** examples.

## What the sources establish

| Source | Evidence | Open questions |
| --- | --- | --- |
| BrainForge thesis, §§4.3 and 5.5 | The clinical data are described as interictal events from two patients in the Sun et al. cohort. Table 5.6 names P2 and P3. The scorer selects the region with the highest mean predicted amplitude over time and measures Euclidean distance to the mean coordinate of the clinically identified resection regions. | Exact exports, spike/window selection, channel order, filter/reference/normalization, resection IDs and coordinates, atlas registration, model weights and original scoring output. The thesis does not specify how it handles amplitude polarity. |
| Sun et al. 2022 and Figshare v1 | The release used a 76-channel 10–10 acquisition, removed the reference channel, and applied 1–40 Hz filtering and common-average reference. The MAT has IDs 1–20, including 2 and 3, one 75-value spike-peak map per ID, and ordered labels in `eloc`. | No 500-sample windows or resection geometry in this release. Its patient labels alone do not establish a recording match across the releases. |
| BrainForge's April real-data branch | All ten P2/P3 input blobs match the original DeepSIF ictal release. The branch includes an alternate evaluation framework whose reported localization field is correlation-based. Its MATLAB example uses the released ictal data and expects a separate `rnn_test.mat`. | The branch has neither that output nor a run record tying the windows, checkpoints or metrics to Table 5.6. |
| BrainForge's July ViT-ESI repository | The real-data ViT entry point accepts a MAT input and chosen weights, normalizes each window by its maximum absolute value, applies GFP scaling by default, and can score supplied one-based ground-truth region IDs. The companion scorer ranks regions by mean **absolute** amplitude. | These are code paths, with no recovered command or output establishing the settings or files used for the table. The matcher accepts an explicit weights path, so repository defaults cannot establish checkpoint identity. |
| Local handoff and archives | Checked the thesis PDF and local summary, repository handoff notes, meeting notes, sibling code and local data names, the public BrainForge refs and releases, and prior real-data output folders. The backend's tracked deployment checkpoint and the local October 4k/50-epoch ViTESI checkpoint are identifiable as separate artifacts. | No run log or archive maps either checkpoint to the table. An exact replay would require the original interictal exports or a verifiable archive location, the historical EEG and reference preprocessing/registration, the exact weights, and the original scoring command or predictions. |

Local thesis file `Solving The EEG Inverse Problem With Deep Learning Methods Brainforge - Final Report (Thesis).pdf` has SHA-256 `9d5aaf2ec62f5574a8f9cee7255a5fd71c3e02d122291b0c1e9e43de4ece17ac`. External evidence is pinned here. [Interictal paper](https://doi.org/10.1073/pnas.2201128119) · [Figshare v1 metadata](https://api.figshare.com/v2/articles/19688043/versions/1) · [BrainForge April branch commit](https://github.com/Project-BrainForge/ViT-ESI-updated/commit/7480304c835d5142bd47c375aa9b6ab24d06a9a2) · [July ViT entry point](https://github.com/Project-BrainForge/ViT-ESI/blob/e8b21d915f553fa2019e66f840f229fc87aad394/model_training/predict/eval_real_vit.py) · [Backend checkpoint revision](https://github.com/Project-BrainForge/EEG-Viz-BE/commit/2704ccb50b3ae9e607bd41eb618ecc2788f09a7e)

### Table 5.6 units

The table on thesis page 39 prints the following values. Preserve the printed labels pending confirmation.

| Patient | sLORETA | 1D-CNN | LSTM | DeepSIF | ViTESI |
| --- | ---: | ---: | ---: | ---: | ---: |
| P2 | 0.048 mm | 0.020 mm | 0.056 mm | 0.033 mm | 0.013 mm |
| P3 | 0.089 mm | 0.053 mm | 0.094 mm | 0.070 mm | 0.045 mm |

The inherited `sources_fsav_994.mat` has a coordinate span of approximately 0.138 × 0.171 × 0.122, consistent with metres. The 20k fsaverage surface spans about 139 × 174 × 128, consistent with millimetres. The July scorer returns the raw Euclidean norm of the supplied positions and its caller labels the result `mm` without scaling. This is direct evidence of a possible metre-to-millimetre reporting error in a relevant scorer. Without the coordinate file and scoring output for Table 5.6, its values cannot be converted with confidence. [Template positions](https://github.com/Project-Synapse-AI/ViT-ESI-updated/blob/7d650c124e48ae91cc1b8243964f03891b319e76/anatomy/sources_fsav_994.mat) · [Localization function](https://github.com/Project-BrainForge/ViT-ESI/blob/e8b21d915f553fa2019e66f840f229fc87aad394/model_training/utils/utl_metrics.py#L148-L221)

## Frozen exploratory inputs

- Three ordered `data1`–`data3` windows per patient. Each contains one finite `float64` matrix with 500 rows and 75 columns. The source example uses 500 Hz. The manifest preserves the released values and order for the evaluator.
- The releases use a shared 994-region template convention and template lead field. Each patient surface has all 994 zero-based IDs in `rm`, and its resection IDs map to that same surface. All supplied projected resection points coincide with vertices on their corresponding patient mesh. For #24, score the predicted region centroid against the equally weighted mean of the resection-region centroids, formed in the same patient's Curry coordinate frame. Treat Curry coordinates as millimetres based on the anatomical scale and source workflow. The MAT files lack explicit unit declarations.
- The pinned `electrode_75.mat` and public interictal `eloc` label arrays match exactly. The ictal example references that template, and the ictal inference code reads the data columns directly. The window MATs contain only `data`. Preserving the released column order with the pinned montage is an explicit assumption of this exploratory protocol. A recording-level electrode map and an independently rerunnable patient-to-template registration were unavailable.
- The clinical masks provide a resection reference for each patient. Keep windows grouped by patient in the analysis.

[DeepSIF ictal paper](https://doi.org/10.1002/advs.202405246) · [Pinned example tree](https://github.com/bfinl/DeepSIF/tree/03ccfd7525dcd74248af7787e78c5c21f4fbf143/ictal/examples) · [Pinned ictal inference entry point](https://github.com/bfinl/DeepSIF/blob/03ccfd7525dcd74248af7787e78c5c21f4fbf143/eval_real.py)

## Handoff to #24

Resolve patient paths relative to a separate DeepSIF checkout of the manifest's source revision. Verify the SHA-256 and expected MAT keys and shapes before evaluation. Use the manifest's ordered labels for the template, with the recorded assumption about the window columns. Convert model inputs to channel-first and record all further preprocessing. Keep any Table 5.6 historical replay pending source verification. For the relative comparison, #24 specifies the validation-selected ViTESI checkpoint from #4.

