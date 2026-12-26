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

Not computed yet. They come from the saved maps and do not change anything above.

## Limits

- Simulated spikes at one input setting (condition 0), with the same head model used to make and to solve the data. This is not evidence about patients.
- The claim covers single spikes on grown patches with 15 dB background, scored at the largest EEG peak. Pairs, 10-region patches, other backgrounds and single SNRs are descriptive, with no correction for the number of comparisons.
- The comparison is with the released DeepSIF weights, not with a DeepSIF trained on the same data as ViTESI.
