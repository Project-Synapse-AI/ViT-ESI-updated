# M3 results · 240 foci

## Outcome

### ViTESI 6L: one margin met

ViTESI 6L is **not** shown to be close to DeepSIF, because that needs both margins. Over 232 new foci the distance margin is met and the average precision margin is undecided. Average precision differs by −0.090 [−0.111, −0.070] and distance error by +0.86 mm [+0.63, +1.10]. Report this as one of two margins met, and do not lead with the one that passed. Beside it: recall is 17.7 points lower [−19.8, −15.6], precision is 3.0 points higher [+0.9, +5.0], and it marks 5.3 fewer regions on average. For reference, the average precision interval excludes zero, in favour of DeepSIF, and the distance interval excludes zero, in favour of DeepSIF.

### ViTESI 3L: one margin met

*3L is reported for information only and supports no claim, because 6L had to pass first.*

ViTESI 3L is **not** shown to be close to DeepSIF, because that needs both margins. Over 232 new foci the distance margin is met and the average precision margin is undecided. Average precision differs by −0.088 [−0.108, −0.068] and distance error by +0.85 mm [+0.61, +1.08]. Report this as one of two margins met, and do not lead with the one that passed. Beside it: recall is 14.3 points lower [−16.5, −12.2], precision is 0.5 points higher [−1.6, +2.7], and it marks 2.2 fewer regions on average. For reference, the average precision interval excludes zero, in favour of DeepSIF, and the distance interval excludes zero, in favour of DeepSIF.

| ViTESI minus DeepSIF | Margin | Mean [95% interval] | Status |
|---|---:|---:|---:|
| ViTESI 6L, AP | −0.075 | −0.090 [−0.111, −0.070] | undecided |
| ViTESI 6L, distance mm | +1.50 | +0.86 [+0.63, +1.10] | met |
| ViTESI 3L, AP | −0.075 | −0.088 [−0.108, −0.068] | undecided |
| ViTESI 3L, distance mm | +1.50 | +0.85 [+0.61, +1.08] | met |

![Margins](margins.png)

## Foci, spikes and empty maps

- **Foci with no usable window:** 8 of 240 (3.3%): 277, 417, 839, 908, 909, 920, 923, 936. Reported and left out, as planned.
- **Scored:** 232 foci, 1258 different spikes, 116 pairs that share no focus. 2220 of 5365 clips were usable.
- **Inputs where a model marked nothing** (largest EEG peak, all conditions): ViTESI 6L 0 of 37152, ViTESI 3L 0 of 37152, DeepSIF 0 of 37152, sLORETA 0 of 37152.

## Single spikes, grown patches, 15 dB background

| Model | AP | Precision % | Recall % | F1 % | Distance mm | Regions |
|---|---:|---:|---:|---:|---:|---:|
| ViTESI 6L | 0.713 | 61.5 | 70.2 | 62.2 | 3.88 | 25.6 |
| ViTESI 3L | 0.715 | 59.1 | 73.6 | 61.7 | 3.87 | 28.8 |
| DeepSIF | 0.804 | 58.5 | 88.0 | 68.4 | 3.02 | 30.9 |
| sLORETA | 0.426 | 13.5 | 81.6 | 22.8 | 11.49 | 130.1 |

True patches average 20.4 regions.

### The gap that must be stated beside any claim

| ViTESI minus DeepSIF | Recall, points | Precision, points | F1, points | Regions |
|---|---:|---:|---:|---:|
| ViTESI 6L | −17.7 [−19.8, −15.6] | +3.0 [+0.9, +5.0] | −6.2 [−7.8, −4.6] | −5.3 [−6.5, −4.1] |
| ViTESI 3L | −14.3 [−16.5, −12.2] | +0.5 [−1.6, +2.7] | −6.6 [−8.2, −5.1] | −2.2 [−3.7, −0.6] |

![Recall gap](recall_gap.png)

### By sensor SNR

Descriptive, no claim.

| SNR, model | AP | Precision % | Recall % | F1 % | Distance mm | Regions |
|---|---:|---:|---:|---:|---:|---:|
| 5 dB, ViTESI 6L | 0.714 | 61.6 | 70.3 | 62.3 | 3.87 | 25.5 |
| 5 dB, ViTESI 3L | 0.715 | 58.7 | 73.9 | 61.7 | 3.87 | 29.1 |
| 5 dB, DeepSIF | 0.803 | 58.5 | 88.0 | 68.4 | 3.02 | 31.0 |
| 5 dB, sLORETA | 0.414 | 13.5 | 80.6 | 22.6 | 11.92 | 131.7 |
| 10 dB, ViTESI 6L | 0.713 | 61.5 | 70.3 | 62.3 | 3.87 | 25.6 |
| 10 dB, ViTESI 3L | 0.716 | 59.2 | 73.6 | 61.8 | 3.87 | 28.7 |
| 10 dB, DeepSIF | 0.804 | 58.5 | 88.0 | 68.4 | 3.02 | 30.9 |
| 10 dB, sLORETA | 0.426 | 13.6 | 81.6 | 22.9 | 11.39 | 128.9 |
| 15 dB, ViTESI 6L | 0.713 | 61.5 | 70.1 | 62.1 | 3.90 | 25.6 |
| 15 dB, ViTESI 3L | 0.715 | 59.1 | 73.4 | 61.7 | 3.88 | 28.6 |
| 15 dB, DeepSIF | 0.804 | 58.5 | 87.9 | 68.4 | 3.02 | 30.9 |
| 15 dB, sLORETA | 0.430 | 13.5 | 82.0 | 22.8 | 11.32 | 129.7 |
| 20 dB, ViTESI 6L | 0.713 | 61.4 | 70.2 | 62.1 | 3.89 | 25.7 |
| 20 dB, ViTESI 3L | 0.715 | 59.3 | 73.5 | 61.9 | 3.86 | 28.6 |
| 20 dB, DeepSIF | 0.804 | 58.6 | 88.0 | 68.4 | 3.02 | 30.9 |
| 20 dB, sLORETA | 0.432 | 13.5 | 82.1 | 22.7 | 11.32 | 130.2 |

| SNR, ViTESI minus DeepSIF | AP | Distance mm | Recall, points | Precision, points |
|---|---:|---:|---:|---:|
| 5 dB, ViTESI 6L | −0.090 [−0.110, −0.069] | +0.85 [+0.61, +1.09] | −17.7 [−19.8, −15.6] | +3.0 [+1.0, +5.1] |
| 5 dB, ViTESI 3L | −0.088 [−0.108, −0.068] | +0.84 [+0.61, +1.07] | −14.0 [−16.2, −11.9] | +0.2 [−1.9, +2.3] |
| 10 dB, ViTESI 6L | −0.090 [−0.111, −0.070] | +0.85 [+0.62, +1.09] | −17.7 [−19.8, −15.6] | +3.0 [+1.0, +5.0] |
| 10 dB, ViTESI 3L | −0.088 [−0.108, −0.068] | +0.85 [+0.61, +1.08] | −14.3 [−16.5, −12.2] | +0.7 [−1.4, +2.8] |
| 15 dB, ViTESI 6L | −0.091 [−0.111, −0.070] | +0.87 [+0.63, +1.11] | −17.8 [−19.9, −15.7] | +3.0 [+1.0, +5.0] |
| 15 dB, ViTESI 3L | −0.089 [−0.109, −0.068] | +0.86 [+0.62, +1.09] | −14.5 [−16.7, −12.3] | +0.6 [−1.5, +2.7] |
| 20 dB, ViTESI 6L | −0.091 [−0.111, −0.070] | +0.87 [+0.64, +1.11] | −17.8 [−19.9, −15.6] | +2.8 [+0.8, +4.8] |
| 20 dB, ViTESI 3L | −0.089 [−0.109, −0.068] | +0.84 [+0.61, +1.08] | −14.4 [−16.6, −12.2] | +0.7 [−1.4, +2.8] |

![By SNR](by_snr.png)

## Two spikes, 15 dB background

Descriptive, no claim. Staggered pairs are timed from the EEG only; known spike times are shown beside them. `All EEG peaks` combines maps, so it has no AP.

| Pair, timing, model | AP | Precision % | Recall % | F1 % | Distance mm | Regions |
|---|---:|---:|---:|---:|---:|---:|
| 0 ms, equal, largest EEG peak, ViTESI 6L | 0.425 | 36.4 | 54.7 | 40.3 | 11.55 | 67.0 |
| 0 ms, equal, largest EEG peak, ViTESI 3L | 0.471 | 39.8 | 61.7 | 44.2 | 9.99 | 73.7 |
| 0 ms, equal, largest EEG peak, DeepSIF | 0.429 | 40.9 | 47.0 | 41.9 | 14.25 | 47.3 |
| 0 ms, equal, largest EEG peak, sLORETA | 0.352 | 16.3 | 73.8 | 26.4 | 10.97 | 189.3 |
| 0 ms, native amplitude, largest EEG peak, ViTESI 6L | 0.445 | 50.6 | 44.4 | 42.1 | 15.79 | 44.8 |
| 0 ms, native amplitude, largest EEG peak, ViTESI 3L | 0.452 | 50.8 | 48.1 | 44.0 | 15.21 | 48.4 |
| 0 ms, native amplitude, largest EEG peak, DeepSIF | 0.466 | 54.1 | 46.1 | 48.5 | 17.64 | 35.1 |
| 0 ms, native amplitude, largest EEG peak, sLORETA | 0.323 | 16.7 | 61.8 | 25.7 | 13.90 | 157.6 |
| 0 ms, 10-region patches, largest EEG peak, ViTESI 6L | 0.326 | 21.8 | 56.5 | 28.7 | 14.49 | 63.9 |
| 0 ms, 10-region patches, largest EEG peak, ViTESI 3L | 0.372 | 26.0 | 63.6 | 33.5 | 12.77 | 63.6 |
| 0 ms, 10-region patches, largest EEG peak, DeepSIF | 0.288 | 23.1 | 51.4 | 30.9 | 17.12 | 47.3 |
| 0 ms, 10-region patches, largest EEG peak, sLORETA | 0.333 | 9.5 | 78.9 | 16.9 | 12.61 | 173.1 |
| 50 ms, all EEG peaks (main), ViTESI 6L | – | 52.9 | 61.8 | 53.5 | 8.72 | 52.3 |
| 50 ms, all EEG peaks (main), ViTESI 3L | – | 50.1 | 64.5 | 52.8 | 8.72 | 59.0 |
| 50 ms, all EEG peaks (main), DeepSIF | – | 52.8 | 75.7 | 59.9 | 8.61 | 61.9 |
| 50 ms, all EEG peaks (main), sLORETA | – | 14.1 | 73.2 | 23.1 | 13.61 | 222.1 |
| 50 ms, known spike times, ViTESI 6L | 0.668 | 54.9 | 70.8 | 57.9 | 5.17 | 30.8 |
| 50 ms, known spike times, ViTESI 3L | 0.670 | 53.8 | 73.8 | 57.7 | 5.07 | 34.6 |
| 50 ms, known spike times, DeepSIF | 0.769 | 55.3 | 88.5 | 66.4 | 3.59 | 33.2 |
| 50 ms, known spike times, sLORETA | 0.427 | 13.4 | 81.5 | 22.5 | 12.19 | 134.6 |
| 200 ms, all EEG peaks (main), ViTESI 6L | – | 58.6 | 68.9 | 61.3 | 4.31 | 50.9 |
| 200 ms, all EEG peaks (main), ViTESI 3L | – | 54.7 | 72.0 | 59.9 | 4.46 | 58.0 |
| 200 ms, all EEG peaks (main), DeepSIF | – | 55.8 | 88.7 | 67.5 | 3.36 | 66.3 |
| 200 ms, all EEG peaks (main), sLORETA | – | 13.8 | 83.0 | 23.5 | 11.46 | 255.8 |
| 200 ms, known spike times, ViTESI 6L | 0.705 | 61.9 | 69.2 | 61.7 | 4.07 | 25.2 |
| 200 ms, known spike times, ViTESI 3L | 0.707 | 59.0 | 72.2 | 60.8 | 4.08 | 28.7 |
| 200 ms, known spike times, DeepSIF | 0.799 | 57.9 | 89.1 | 68.6 | 3.02 | 31.6 |
| 200 ms, known spike times, sLORETA | 0.426 | 13.3 | 81.7 | 22.4 | 12.01 | 133.7 |

| ViTESI minus DeepSIF | Recall, points | Precision, points | Distance mm | Regions |
|---|---:|---:|---:|---:|
| 0 ms, equal, largest EEG peak, ViTESI 6L | +7.7 [+1.5, +14.0] | −4.6 [−8.3, −0.8] | −2.70 [−4.91, −0.49] | +19.8 [+11.4, +28.2] |
| 0 ms, equal, largest EEG peak, ViTESI 3L | +14.7 [+8.6, +20.8] | −1.2 [−5.1, +2.7] | −4.26 [−6.34, −2.18] | +26.4 [+17.8, +35.0] |
| 0 ms, native amplitude, largest EEG peak, ViTESI 6L | −1.7 [−6.0, +2.6] | −3.4 [−7.5, +0.6] | −1.85 [−3.51, −0.20] | +9.7 [+3.5, +15.9] |
| 0 ms, native amplitude, largest EEG peak, ViTESI 3L | +2.0 [−2.5, +6.6] | −3.3 [−7.5, +1.0] | −2.43 [−3.94, −0.91] | +13.3 [+6.8, +19.8] |
| 0 ms, 10-region patches, largest EEG peak, ViTESI 6L | +5.1 [−1.0, +11.2] | −1.3 [−4.0, +1.5] | −2.63 [−4.68, −0.57] | +16.6 [+8.1, +25.1] |
| 0 ms, 10-region patches, largest EEG peak, ViTESI 3L | +12.2 [+6.2, +18.2] | +2.9 [+0.0, +5.8] | −4.35 [−6.38, −2.32] | +16.3 [+7.8, +24.7] |
| 50 ms, all EEG peaks (main), ViTESI 6L | −14.0 [−17.0, −10.9] | +0.1 [−3.0, +3.2] | +0.10 [−0.82, +1.03] | −9.5 [−14.7, −4.3] |
| 50 ms, all EEG peaks (main), ViTESI 3L | −11.2 [−14.3, −8.1] | −2.7 [−6.0, +0.6] | +0.11 [−0.89, +1.11] | −2.8 [−8.6, +2.9] |
| 50 ms, known spike times, ViTESI 6L | −17.7 [−20.7, −14.7] | −0.4 [−3.4, +2.7] | +1.58 [+1.01, +2.15] | −2.4 [−5.1, +0.3] |
| 50 ms, known spike times, ViTESI 3L | −14.7 [−17.5, −11.9] | −1.5 [−4.5, +1.6] | +1.48 [+0.90, +2.06] | +1.4 [−1.8, +4.5] |
| 200 ms, all EEG peaks (main), ViTESI 6L | −19.8 [−22.6, −17.0] | +2.7 [−0.0, +5.5] | +0.95 [+0.60, +1.31] | −15.4 [−19.1, −11.7] |
| 200 ms, all EEG peaks (main), ViTESI 3L | −16.7 [−19.4, −14.0] | −1.1 [−3.9, +1.7] | +1.10 [+0.72, +1.47] | −8.3 [−12.7, −3.8] |
| 200 ms, known spike times, ViTESI 6L | −19.9 [−22.6, −17.2] | +4.0 [+1.2, +6.8] | +1.05 [+0.68, +1.42] | −6.3 [−8.2, −4.5] |
| 200 ms, known spike times, ViTESI 3L | −16.9 [−19.6, −14.2] | +1.1 [−1.6, +3.9] | +1.05 [+0.71, +1.39] | −2.8 [−5.1, −0.6] |

| Pair | Inputs where the EEG shows only one peak |
|---|---:|
| 50 ms | 124 of 464 (27%) |
| 200 ms | 0 of 464 (0%) |

Where only one peak is found, a spike can be missed because of the timing rule and not the model.

![Pairs](pairs.png)

## Agreed secondary measures

These follow the evaluation protocol of 17 December 2026. They carry **no margin and no claim**. That protocol lists symmetric distance as a secondary result; here it is one of our two tests, because the margins fixed on 23 December use it. Definitions are in `agreed_measures.py`.

Single spikes, grown patches, 15 dB background, at the largest EEG peak. Brackets are 95% bootstrap intervals over foci.

| Measure | ViTESI 6L | ViTESI 3L | DeepSIF | sLORETA |
|---|---:|---:|---:|---:|
| AUC | 0.975 [0.971, 0.978] | 0.978 [0.975, 0.982] | 0.994 [0.994, 0.995] | 0.917 [0.912, 0.922] |
| AUPRC | 0.713 [0.695, 0.731] | 0.715 [0.697, 0.733] | 0.804 [0.792, 0.815] | 0.426 [0.410, 0.441] |
| Energy inside the truth, % | 67.1 [65.4, 68.7] | 64.9 [63.1, 66.7] | 66.6 [65.4, 67.7] | 19.6 [18.9, 20.4] |
| Wasserstein, mm | 41.8 [40.7, 43.0] | 41.6 [40.5, 42.7] | 35.0 [34.0, 36.1] | 66.4 [65.5, 67.3] |
| Wasserstein skill | 0.601 [0.592, 0.611] | 0.602 [0.592, 0.612] | 0.667 [0.658, 0.675] | 0.365 [0.357, 0.372] |
| Peak distance, mm | 0.75 [0.51, 1.02] | 0.92 [0.69, 1.18] | 0.65 [0.47, 0.86] | 1.63 [1.38, 1.89] |
| Dispersion, mm | 10.9 [10.5, 11.2] | 11.3 [10.9, 11.7] | 10.5 [10.2, 10.8] | 30.5 [30.1, 30.9] |

| ViTESI minus DeepSIF | ViTESI 6L | ViTESI 3L |
|---|---:|---:|
| AUC | −0.019 [−0.023, −0.016] | −0.016 [−0.020, −0.013] |
| AUPRC | −0.090 [−0.111, −0.071] | −0.088 [−0.108, −0.068] |
| Energy inside the truth, % | +0.5 [−1.4, +2.2] | −1.7 [−3.5, +0.1] |
| Wasserstein, mm | +6.7 [+5.5, +8.0] | +6.6 [+5.4, +7.8] |
| Wasserstein skill | −0.065 [−0.077, −0.053] | −0.065 [−0.076, −0.053] |
| Peak distance, mm | +0.10 [−0.21, +0.42] | +0.27 [−0.04, +0.58] |
| Dispersion, mm | +0.4 [−0.1, +0.8] | +0.8 [+0.3, +1.3] |

| Scrambled map (chance) | ViTESI 6L | ViTESI 3L | DeepSIF | sLORETA |
|---|---:|---:|---:|---:|
| AUC | 0.501 [0.495, 0.507] | 0.507 [0.501, 0.513] | 0.510 [0.503, 0.517] | 0.514 [0.506, 0.522] |
| AUPRC | 0.027 [0.026, 0.029] | 0.027 [0.026, 0.029] | 0.027 [0.026, 0.029] | 0.028 [0.027, 0.030] |
| Energy inside the truth, % | 2.1 [1.8, 2.5] | 2.1 [1.8, 2.5] | 2.2 [1.9, 2.5] | 2.3 [2.1, 2.4] |
| Wasserstein, mm | 105.5 [104.1, 106.7] | 105.5 [104.2, 106.8] | 105.1 [103.6, 106.4] | 105.0 [103.7, 106.3] |
| Wasserstein skill | −0.007 [−0.013, −0.000] | −0.007 [−0.014, −0.001] | −0.003 [−0.010, 0.005] | −0.001 [−0.004, 0.001] |
| Peak distance, mm | 63.27 [60.23, 66.25] | 63.98 [61.02, 66.94] | 67.35 [64.20, 70.52] | 62.08 [59.42, 64.78] |
| Dispersion, mm | 70.0 [68.8, 71.2] | 70.3 [69.2, 71.5] | 70.1 [68.9, 71.3] | 70.1 [69.1, 71.1] |

Chance for energy: the truth covers 2.0% of the cortical surface and 2.1% of the regions. Wasserstein skill is 1 for a perfect map and 0 for a flat one. It depends a little on how neighbouring regions are defined (up to .05 on test maps), so differences of a few hundredths should not be read as real. The atlas does not connect the hemispheres, so we link regions that are each other's nearest on the other side (39 links). Do not compare our Wasserstein distance or skill with other reports unless they cross between hemispheres the same way.

Two spikes at 0 ms, against both patches. Staggered pairs are left out here, because one frame cannot show both spikes.

**0 ms, equal**

| Measure | ViTESI 6L | ViTESI 3L | DeepSIF | sLORETA |
|---|---:|---:|---:|---:|
| AUC | 0.892 [0.873, 0.909] | 0.917 [0.902, 0.930] | 0.886 [0.869, 0.902] | 0.853 [0.845, 0.862] |
| Energy inside the truth, % | 39.1 [35.6, 42.5] | 42.3 [39.3, 45.3] | 43.5 [39.4, 47.6] | 21.3 [20.3, 22.2] |
| Wasserstein skill | 0.408 [0.380, 0.435] | 0.438 [0.417, 0.460] | 0.382 [0.343, 0.419] | 0.304 [0.292, 0.315] |
| Peak distance, mm | 6.77 [4.92, 8.78] | 4.64 [3.15, 6.27] | 8.36 [5.94, 11.05] | 2.33 [1.54, 3.20] |
| Dispersion, mm | 18.0 [16.8, 19.4] | 16.7 [15.6, 17.8] | 17.3 [15.7, 19.1] | 26.6 [26.1, 27.3] |

| ViTESI minus DeepSIF | ViTESI 6L | ViTESI 3L |
|---|---:|---:|
| AUC | +0.006 [−0.015, +0.026] | +0.031 [+0.013, +0.048] |
| Energy inside the truth, % | −4.4 [−8.2, −0.6] | −1.2 [−5.1, +2.8] |
| Wasserstein skill | +0.026 [−0.007, +0.061] | +0.056 [+0.024, +0.091] |
| Peak distance, mm | −1.58 [−4.04, +0.71] | −3.72 [−6.29, −1.41] |
| Dispersion, mm | +0.7 [−0.8, +2.2] | −0.7 [−2.2, +0.9] |

**0 ms, native amplitude**

| Measure | ViTESI 6L | ViTESI 3L | DeepSIF | sLORETA |
|---|---:|---:|---:|---:|
| AUC | 0.849 [0.831, 0.868] | 0.860 [0.840, 0.879] | 0.828 [0.809, 0.847] | 0.816 [0.802, 0.830] |
| Energy inside the truth, % | 54.8 [51.0, 58.6] | 55.0 [51.4, 58.6] | 58.9 [55.3, 62.4] | 22.2 [21.1, 23.3] |
| Wasserstein skill | 0.380 [0.351, 0.409] | 0.381 [0.352, 0.410] | 0.351 [0.311, 0.391] | 0.273 [0.254, 0.291] |
| Peak distance, mm | 3.05 [1.97, 4.21] | 2.67 [1.75, 3.66] | 3.98 [2.40, 5.83] | 1.53 [0.92, 2.21] |
| Dispersion, mm | 13.3 [12.3, 14.3] | 12.7 [11.8, 13.7] | 12.2 [11.0, 13.5] | 26.5 [25.9, 27.1] |

| ViTESI minus DeepSIF | ViTESI 6L | ViTESI 3L |
|---|---:|---:|
| AUC | +0.022 [+0.002, +0.041] | +0.032 [+0.013, +0.051] |
| Energy inside the truth, % | −4.1 [−8.0, −0.3] | −4.0 [−7.8, −0.0] |
| Wasserstein skill | +0.029 [+0.003, +0.056] | +0.030 [+0.005, +0.055] |
| Peak distance, mm | −0.93 [−2.68, +0.64] | −1.32 [−3.06, +0.24] |
| Dispersion, mm | +1.1 [−0.1, +2.2] | +0.5 [−0.8, +1.7] |

**0 ms, 10-region patches**

| Measure | ViTESI 6L | ViTESI 3L | DeepSIF | sLORETA |
|---|---:|---:|---:|---:|
| AUC | 0.890 [0.869, 0.910] | 0.914 [0.896, 0.931] | 0.890 [0.872, 0.907] | 0.887 [0.876, 0.897] |
| Energy inside the truth, % | 25.2 [22.2, 28.2] | 29.9 [26.7, 33.1] | 25.1 [22.3, 27.9] | 14.6 [14.0, 15.3] |
| Wasserstein skill | 0.373 [0.348, 0.397] | 0.402 [0.380, 0.424] | 0.345 [0.314, 0.376] | 0.306 [0.294, 0.318] |
| Peak distance, mm | 9.86 [7.83, 11.99] | 8.04 [6.14, 10.13] | 14.84 [11.76, 18.01] | 3.16 [2.20, 4.14] |
| Dispersion, mm | 23.0 [21.6, 24.5] | 20.6 [19.3, 21.9] | 23.1 [21.1, 25.1] | 29.4 [28.8, 29.9] |

| ViTESI minus DeepSIF | ViTESI 6L | ViTESI 3L |
|---|---:|---:|
| AUC | +0.000 [−0.021, +0.020] | +0.024 [+0.005, +0.043] |
| Energy inside the truth, % | +0.1 [−2.8, +3.0] | +4.8 [+1.4, +8.1] |
| Wasserstein skill | +0.028 [+0.001, +0.055] | +0.057 [+0.030, +0.085] |
| Peak distance, mm | −4.98 [−8.16, −1.91] | −6.80 [−10.26, −3.48] |
| Dispersion, mm | −0.1 [−1.9, +1.6] | −2.5 [−4.3, −0.7] |

## Limits

- Simulated spikes at one input setting (condition 0), with the same head model used to make and to solve the data. This is not evidence about patients.
- The claim covers single spikes on grown patches with 15 dB background, scored at the largest EEG peak. Pairs, 10-region patches, other backgrounds and single SNRs are descriptive, with no correction for the number of comparisons.
- The comparison is with the released DeepSIF weights, not with a DeepSIF trained on the same data as ViTESI.
