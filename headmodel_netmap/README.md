# 32- and 128-electrode nets mapped onto the 256-electrode HydroCel net

Same approach as `headmodel_75map/` in `fernandonpa/185_head-training`: every electrode of the smaller net is paired with one sensor
of the large net (one-to-one, smallest total squared distance, 20 mm limit). No electrode is dropped.

| Set | Kept | Distance mean / max | Region scalp maps vs the real net (median / lowest correlation) | Rank | Sensors in ccepcoreg (185) |
|---|---|---|---|---|---|
| `32map` | 32 of 32 | 7.6 / 12.8 mm | 0.995 / 0.968 | 31 | 22 |
| `128map` | 128 of 128 | 7.9 / 19.6 mm | 0.993 / 0.981 | 127 | 103 |

**Why not subsets of the 185** (`ablation/185-subsets-128-32`, and the 20 mm rule of `headmodel_60sub/`): the 185 has no face or neck
sensors, so matching these nets within 20 mm keeps only about 22 and 109 electrodes. The even-spacing subsets keep 32 and 128 but are
not a real net.

**Difference from `75map`:** distances are straight-line between template positions, not arc length along the scalp, and there is no
midline rule. **Limit:** the stimulation data (ccepcoreg) lacks 10 of the 32 and 25 of the 128 sensors; how to validate on it is open.

- `build_headmodel_netmap.py`: selection and head model. `outputs/`: mapping tables and summaries (from `--select_only`).
- `../kaggle_netmap/make_notebooks_netmap.py`: builds the ViT-ESI and DeepSIF notebooks for these two sets (and for `../headmodel_sub75/`)
  from the team's `{ViTESI,DeepSIF}_75map_broadband_newmetrics_kaggle.ipynb`, pinned to commit `0a7a09a`.
- The notebook builds the `.mat` files itself. They are never committed.

**Protocol:** the 22 December reports' (broadband 1-300 Hz, 500 samples at 1000 Hz, SNR 5-15 dB, 8000 / 2000 samples, batch 64, 16-bit).
Not comparable with the frozen-dataset ablations (`train8k_s0` / `test2k_s1`), whose localisation error is also a different metric.

**Status:** selection, configuration check and a 12-sample data generation pass locally. On Kaggle the full head model build passes for
both nets and the sLORETA operator for 32. Training and evaluation have not been run; run `QUICK_TEST = True` first.
