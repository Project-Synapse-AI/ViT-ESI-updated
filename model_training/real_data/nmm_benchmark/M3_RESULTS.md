# M3 results · is ViTESI close to DeepSIF?

**ViTESI 6L is not shown to be close to the released DeepSIF.** That needed both margins, and only one of the two is met. Scored on 27 December 2026 over 232 new foci, with the margins, the cases and the [interpretation](M3_INTERPRETATION.md) fixed before scoring.

| ViTESI 6L minus DeepSIF | Mean [95% interval] | Margin | Status |
|---|---:|---:|---|
| Average precision | −0.090 [−0.111, −0.070] | −0.075 | **Undecided** |
| Recall, points | −17.7 [−19.8, −15.6] | none | Must be stated |
| Distance, mm | +0.86 [+0.63, +1.10] | +1.5 | Met |

- **Average precision:** the mean is beyond the margin, but the interval contains it. The data cannot tell whether the loss is larger than we agreed to accept.
- **Recall:** 6L finds 70.2% of the true regions and DeepSIF 88.0%.
- **Both margin intervals exclude zero, in favour of DeepSIF.** Within the distance margin does not mean equal.
- **Beside it:** precision is 3.0 points higher [+0.9, +5.0], F1 is 6.2 points lower [−7.8, −4.6], and 6L marks 5.3 fewer regions [−6.5, −4.1].

| Model | AP | Precision % | Recall % | F1 % | Distance mm | Regions |
|---|---:|---:|---:|---:|---:|---:|
| ViTESI 6L | 0.713 | 61.5 | 70.2 | 62.2 | 3.88 | 25.6 |
| ViTESI 3L | 0.715 | 59.1 | 73.6 | 61.7 | 3.87 | 28.8 |
| DeepSIF | 0.804 | 58.5 | 88.0 | 68.4 | 3.02 | 30.9 |
| sLORETA | 0.426 | 13.5 | 81.6 | 22.8 | 11.49 | 130.1 |

Single spikes on grown patches, 15 dB background, largest EEG peak, mean over four SNRs, one value per focus. True patches average 20.4 regions.

3L is reported for information only and supports no claim, because 6L had to pass first. The [full report](m3_results/report.md) has 3L, each SNR, spike pairs and all figures.

![Margins](m3_results/margins.png)

![Recall gap](m3_results/recall_gap.png)

## Agreed secondary measures

From the 17 December protocol. They carry **no margin and no claim**, and do not change the result above. Same inputs as the first table, 95% bootstrap intervals over foci.

| Measure | ViTESI 6L | DeepSIF | 6L minus DeepSIF |
|---|---:|---:|---:|
| AUC | 0.975 | 0.994 | −0.019 [−0.023, −0.016] |
| Wasserstein distance, mm | 41.8 | 35.0 | +6.7 [+5.5, +8.0] |
| Wasserstein skill | 0.601 | 0.667 | −0.065 [−0.077, −0.053] |
| Energy inside the truth, % | 67.1 | 66.6 | +0.5 [−1.4, +2.2] |
| Peak distance, mm | 0.75 | 0.65 | +0.10 [−0.21, +0.42] |
| Dispersion, mm | 10.9 | 10.5 | +0.4 [−0.1, +0.8] |

- **DeepSIF is better on AUC and Wasserstein.** The skill gap is only a little larger than the .05 that the choice of neighbouring regions can cause, so read it with care.
- **No clear difference** in energy inside the truth, peak distance or dispersion. Both models put the strongest region in or very near the true patch. That does not show the two are equal, because no margin was set for these.
- Scrambled maps give chance values: AUC about .50, energy 2.1% and skill about 0.
- Our Wasserstein distance links the two hemispheres with 39 region pairs. Do not compare it with other reports unless they cross between hemispheres the same way.

3L, sLORETA and pairs at 0 ms are in the [full report](m3_results/report.md#agreed-secondary-measures). Computed from the maps saved during scoring, without running a model again.

## With weaker or stronger background

Descriptive only. The claim test covers 15 dB background, and no correction is made for the number of comparisons. The first three rows use 95% t intervals over the 232 foci and the rest use bootstrap intervals.

| ViTESI 6L minus DeepSIF | No background | 15 dB (main test) | 5 dB (strongest) |
|---|---:|---:|---:|
| Average precision | −0.086 [−0.106, −0.066] | −0.090 [−0.111, −0.070] | −0.119 [−0.141, −0.097] |
| Recall, points | −19.6 [−21.7, −17.5] | −17.7 [−19.8, −15.6] | −16.1 [−18.2, −13.9] |
| Distance, mm | +0.79 [+0.56, +1.03] | +0.86 [+0.63, +1.10] | +1.46 [+1.18, +1.74] |
| AUC | −0.017 [−0.021, −0.015] | −0.019 [−0.023, −0.016] | −0.026 [−0.031, −0.022] |
| Wasserstein distance, mm | +5.5 [+4.3, +6.8] | +6.7 [+5.5, +8.0] | +12.4 [+11.1, +13.7] |
| Energy inside the truth, points | +2.4 [+0.6, +4.2] | +0.5 [−1.4, +2.2] | −5.8 [−7.8, −3.9] |
| Peak distance, mm | +0.09 [−0.22, +0.40] | +0.10 [−0.21, +0.42] | +0.70 [+0.29, +1.14] |
| Dispersion, mm | −0.3 [−0.7, +0.2] | +0.4 [−0.1, +0.8] | +3.6 [+3.0, +4.2] |

DeepSIF's lead is largest with the strongest background on every measure except recall, where the gap is a little smaller. There, energy inside the truth, peak distance and dispersion also favour DeepSIF. Without background, 6L puts slightly more energy inside the truth. Every cell is in [`measures_all_summary.csv`](m3_results/measures_all_summary.csv) and [`contrasts.csv`](m3_results/contrasts.csv).

## What each model was trained on

This limits what the comparison shows. It does not change the result above.

| Model | Training data | Where recorded |
|---|---|---|
| ViTESI 6L (`532cbeee`), 3L (`aa050e47`) | SEREEGA set `train8k_s0`: 6,000 training and 2,000 validation samples, 5 dB noise | [A4 results](../../ablation/A4_RESULTS.md), [frozen datasets](../../../data_generation/FROZEN_DATASETS.md) |
| DeepSIF (`569c04fd`) | Neural mass model simulations made by its authors | [Paper](https://doi.org/10.1073/pnas.2201128119) and its code repository. The weights file does not say which exact set was used |
| sLORETA | None, it is a fixed linear method | |

M3 is made with a neural mass model too, so it is closer to DeepSIF's kind of training data than to ViTESI's. M3 therefore compares two released models as they are. It cannot separate the network design from the training data, and it does not show what either would do if both were trained on the same data.

## Foci left out

8 of 240 foci (3.3%) have no usable window, so there is no clean spike to score: 277, 417, 839, 908, 909, 920, 923 and 936. This was decided from the simulated source, without any model. No model gave an empty map at the EEG peak.

## The run was stopped once and started again

1. The cases were committed first (`de3acf4`): 1,374 cases and the hash of each of 37,152 EEG inputs.
2. The first run stopped after 327 of 387 chunks, because one rebuilt input did not match its committed hash. The scorer refused to score it.
3. **Cause:** the cases were frozen with the default number of maths threads, but the scorer rebuilt them with one. That changed one of the 37,500 values in one input (focus 877) by 9e-10.
4. **Fix** (`f91d91f`): the scorer builds inputs with the same thread setting as the freeze. Hashes, cases, the check, the models and the measures did not change. All 37,152 inputs then matched.
5. No score had been opened. Dasun approved scoring all 387 chunks again from the start with the fixed scorer.
6. The new run was interrupted twice, once to add workers and once because the laptop ran low on memory. Finished chunks were kept, and results do not depend on the number of workers.
7. **All 327 chunks from the first run are identical to the new ones**, in every score and every saved map.

## Checks

- All 240 foci passed the download check: archive hashes, seeds, foci, signal length and clip lists.
- The main table and intervals were recomputed from the raw scores with separate code and match.
- With scrambled labels, average precision is about 0.03 for every model.
- Scored with the committed scorer `f91d91f`, no local changes. Hashes are in [`scoring_manifest.json`](m3_results/scoring_manifest.json), and per-focus values in [`main_by_focus.csv`](m3_results/main_by_focus.csv).

## Limits

- These are simulated spikes at one input setting (condition 0), made and solved with the same head model. This is not evidence about patients.
- The claim test covers only the setting in the first table. Pairs, small patches, other backgrounds and single SNRs are descriptive.
- No foci will be added to settle the undecided margin, because the model differences have now been seen.
