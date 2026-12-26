# Results · 12-foci NMM benchmark · 23 December 2026

All 3,072 inputs scored with the frozen #44 protocol (`81d58d2`), scoring code `79bc94f`. Checkpoints: A4 ViTESI 6L `532cbeee` and 3L `aa050e47`, released DeepSIF `569c04fd`, fixed sLORETA. [Protocol](README.md), fixed before scoring.

**These are development results.** The 12 foci were already examined in M2-R, so they cannot confirm or reject closeness to DeepSIF. Values average four SNRs, then windows, then foci. Brackets are 95% intervals from resampling foci. The intervals are not corrected for the number of comparisons.

## In short

1. **Mild background (15 dB) changes little. Strong background (5 dB) hurts ViTESI more than DeepSIF.**
2. **Patch size still decides who ranks regions better.** DeepSIF leads slightly on 11–37 region patches, without a clear gap. ViTESI leads on 10-region patches.
3. **On two equal spikes at the same moment, ViTESI recovers more of both** (61% against 36% recall), by marking twice the area.

## One source, scored at the largest EEG peak

| Patch | Background | Model | AP | Precision | Recall | Distance mm | Regions marked |
|---|---|---|---:|---:|---:|---:|---:|
| Grown (21.4) | None | 6L | .757 | 68.8% | 69.0% | 3.37 | 22.7 |
| | | 3L | .754 | 67.2% | 73.2% | 3.16 | 25.3 |
| | | DeepSIF | .794 | 58.1% | 88.1% | 3.16 | 32.0 |
| | 15 dB | 6L | .748 | 66.5% | 71.0% | 3.40 | 25.1 |
| | | 3L | .745 | 62.8% | 76.3% | 3.34 | 28.6 |
| | | DeepSIF | .791 | 58.0% | 88.0% | 3.20 | 32.1 |
| | | sLORETA | .426 | 14.1% | 76.1% | 11.52 | 119.2 |
| | 5 dB | 6L | .692 | 55.1% | 75.2% | 4.24 | 33.3 |
| | | 3L | .691 | 49.4% | 81.0% | 4.46 | 40.2 |
| | | DeepSIF | .768 | 57.0% | 86.9% | 3.42 | 32.5 |
| 10 | 15 dB | 6L | .746 | 50.5% | 88.6% | 3.87 | 23.0 |
| | | 3L | .793 | 52.7% | 88.7% | 3.43 | 20.3 |
| | | DeepSIF | .634 | 30.5% | 96.2% | 5.59 | 33.2 |

**ViTESI minus DeepSIF**

| Patch | Background | Model | AP | Precision, points | Recall, points | Distance mm |
|---|---|---|---:|---:|---:|---:|
| Grown | None | 6L | −.037 [−.130, .055] | +10.7 [1.8, 19.1] | −19.1 [−29.5, −8.7] | +0.21 [−1.12, 1.24] |
| | | 3L | −.040 [−.125, .048] | +9.2 [3.5, 14.7] | −14.9 [−23.5, −6.0] | +0.01 [−1.12, 0.83] |
| | **15 dB** | **6L** | **−.043 [−.139, .050]** | +8.6 [0.9, 16.0] | −17.0 [−27.1, −6.9] | **+0.20 [−1.18, 1.27]** |
| | | 3L | −.045 [−.135, .043] | +4.9 [−2.4, 12.1] | −11.6 [−19.7, −2.7] | +0.14 [−1.15, 1.13] |
| | 5 dB | 6L | −.076 [−.184, .027] | −1.8 [−8.2, 5.7] | −11.7 [−22.4, −0.8] | +0.82 [−0.80, 1.99] |
| | | 3L | −.078 [−.191, .033] | −7.6 [−13.8, −1.2] | −5.9 [−16.7, 4.3] | +1.04 [−0.46, 2.34] |
| 10 | None | 6L | +.128 [.015, .247] | +19.9 [7.4, 33.5] | −6.6 [−13.3, −1.2] | −1.57 [−3.85, 0.30] |
| | | 3L | +.155 [.060, .261] | +25.1 [15.1, 36.6] | −8.2 [−15.3, −2.4] | −2.44 [−4.32, −1.14] |
| | 15 dB | 6L | +.112 [.010, .229] | +20.0 [8.4, 33.1] | −7.7 [−14.4, −2.2] | −1.71 [−3.99, 0.10] |
| | | 3L | +.159 [.059, .268] | +22.2 [11.9, 33.9] | −7.5 [−15.2, −1.1] | −2.16 [−4.14, −0.77] |
| | 5 dB | 6L | +.043 [−.057, .162] | +11.9 [2.3, 22.4] | −10.8 [−17.4, −4.8] | −0.61 [−2.70, 1.21] |
| | | 3L | +.076 [−.032, .179] | +4.8 [0.0, 10.4] | −5.3 [−11.5, 0.7] | −0.02 [−0.75, 0.71] |

## Does background make ViTESI worse? Yes, when it is strong

Same spikes and sensor noise, change from no background, grown patches.

| Background | Measure | 6L | 3L | DeepSIF | 6L change minus DeepSIF change |
|---|---|---:|---:|---:|---:|
| 15 dB | AP | −.009 | −.009 | −.003 | −.006 [−.019, .006] |
| | Precision, points | −2.2 | −4.4 | −0.1 | −2.2 [−4.1, 0.3] |
| 5 dB | AP | −.065 | −.064 | −.025 | −.039 [−.084, .009] |
| | Precision, points | −13.7 | −17.9 | −1.1 | −12.6 [−19.1, −6.3] |
| | Recall, points | +6.2 | +7.8 | −1.2 | +7.4 [1.1, 13.4] |
| | Distance mm | +0.87 | +1.30 | +0.26 | +0.61 [0.01, 1.20] |

At 5 dB, ViTESI spreads out: 6L marks 33 regions instead of 23, which costs precision and distance and gains some recall. DeepSIF barely changes. One possible reason is that DeepSIF was trained on NMM data and ViTESI on SEREEGA pulses. This benchmark cannot test that.

## Two sources, 15 dB background, grown patches (43.2 true regions)

`eeg_peak` scores one frame against both patches. `event` scores each spike at its own known time. Each gap keeps its own row. `eeg_peaks` combines the maps at every clear EEG peak and has no AP. After these results were seen, it became the main rule for pairs 50 ms or more apart, and its rows were added then. [Pair rules](M3_DRAFT.md#pair-rules).

| Gap | Rule | AP 6L / 3L / DeepSIF | Precision % | Recall % | F1 % | Distance mm |
|---|---|---:|---:|---:|---:|---:|
| 0 ms | `eeg_peak` | .431 / .504 / .387 | 40.3 / 41.1 / 40.4 | 61.3 / 69.1 / 36.1 | 44.8 / 48.0 / 37.0 | 9.5 / 8.7 / 16.0 |
|  | `event` | .431 / .505 / .387 | 40.3 / 41.6 / 40.5 | 61.2 / 68.4 / 36.3 | 44.8 / 47.7 / 37.1 | 9.4 / 8.8 / 16.0 |
| 50 ms | `eeg_peak` | .460 / .480 / .444 | 60.0 / 54.7 / 55.8 | 38.9 / 44.5 / 43.1 | 43.7 / 46.0 / 48.0 | 18.7 / 17.2 / 18.3 |
|  | `event` | .699 / .717 / .766 | 60.0 / 58.1 / 54.5 | 71.8 / 77.3 / 86.6 | 61.0 / 61.7 / 65.1 | 4.8 / 4.5 / 3.9 |
|  | `eeg_peaks` | n/a | 58.4 / 52.6 / 52.6 | 61.8 / 68.1 / 73.6 | 56.4 / 57.0 / 58.8 | 9.3 / 8.1 / 9.1 |
| 200 ms | `eeg_peak` | .427 / .424 / .463 | 68.7 / 66.1 / 58.7 | 33.3 / 35.6 / 45.2 | 43.1 / 43.9 / 50.5 | 20.2 / 20.0 / 19.0 |
|  | `event` | .754 / .747 / .802 | 68.4 / 64.0 / 57.1 | 70.1 / 76.5 / 87.1 | 66.1 / 66.2 / 67.7 | 3.2 / 3.4 / 3.3 |
|  | `eeg_peaks` | n/a | 65.5 / 59.8 / 54.1 | 69.1 / 75.3 / 85.4 | 65.8 / 65.0 / 64.8 | 3.7 / 4.1 / 4.3 |

- **0 ms:** 6L minus DeepSIF is +25.2 points recall [4.3, 44.9] and −6.6 mm [−15.0, 0.7]. For 3L it is +33.0 points [14.8, 52.6] and −7.4 mm [−16.6, 1.3]. This repeats the M2-R lead on the same foci, so it is not independent confirmation. 6L marks 81 regions and DeepSIF 39.
- **0 ms, native amplitudes:** the 6L recall gain disappears (+0.3 points [−18.9, 22.0]), so the advantage depends on equally strong sources.
- **50 and 200 ms with `eeg_peaks`:** 6L has less recall than DeepSIF (−11.9 points [−23.3, −1.4] at 50 ms, −16.3 [−29.9, −2.6] at 200 ms). F1 and distance show no clear difference.
- **50 and 200 ms at each spike's own time:** the single-source pattern returns. DeepSIF has more recall, ViTESI more precision at 200 ms.

## Controls

- **Shuffled labels:** AP falls to .026–.029 on grown singles, .015–.018 on 10-region singles and .047–.052 on 0 ms pairs, for every model. That is close to the share of true regions (.022, .010 and .043), so the scores come from locating the right regions.
- The same runner reproduced all 192 published M2-R single-spike scores.
- No empty maps in the `eeg_peak` or `event` scores.

## Limits

Twelve foci, one simulation run each. Background is simulated and independent between regions, not real EEG. One set of trained weights per model. Per-case tables stay local in `model_training/results/nmm-benchmark-scores-20261223/`.

## Reproduce

After the build in the [protocol](README.md), with `$py` and `$io` from there:

```powershell
$out = 'model_training/results/NEW_DIR'
& $py -m model_training.real_data.nmm_benchmark_score --reference-root D:/dev/fyp/ViT-ESI-updated-fork @io --out $out   # about 8 minutes, 6 GB GPU
& $py -m model_training.real_data.nmm_benchmark_summary $out
```
