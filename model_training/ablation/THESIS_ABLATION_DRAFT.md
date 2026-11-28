# ViTESI architecture ablation

## Aim and evaluation

We examined how ViTESI's learned temporal attention, encoder depth and parameter count affect EEG source imaging on simulated data. The training set contained 8,000 SEREEGA examples split into 6,000 for training and 2,000 for validation. We selected checkpoints by validation loss and evaluated them on an independent set of 2,000 examples with 5 dB input noise. Each sample received the same noise realization across paired evaluations. We measured localization error (LE), area under the ROC curve (AUC), normalized mean squared error (nMSE), peak signal-to-noise ratio (PSNR) and temporal error.

The inference-time head interventions used the original local ViTESI checkpoint with an independent-test LE of 7.10 mm. The retraining comparisons used a separate six-layer ViTESI control with an independent-test LE of 6.96 mm. Each variant was paired with the reference evaluated under its own protocol. The retrained results use one training seed. We use Wilcoxon signed-rank tests with Holm correction for the independent-test LE comparisons, and report paired mean differences, rank-biserial effects and 95% sample-bootstrap intervals. These intervals describe variability across evaluation samples for the trained checkpoints. Estimating variability across training seeds requires repeated training.

## Attention and fixed averaging

Eliminating the first encoder layer's attention at inference increased mean LE by 11.37 mm (95% interval 11.07 to 11.67 mm). Replacing its attention output with the corresponding training-set mean produced a similar increase of 10.54 mm (10.23 to 10.84 mm). Removing individual first-layer heads had smaller effects. The most influential single head increased mean LE by 0.63 mm with zero masking. This establishes that the trained ViTESI checkpoint relied strongly on its first attention layer under these interventions.

Retraining with global averaging increased LE by 0.61 mm (0.41 to 0.82 mm) and timing error by 3.08 ms. A fixed local window of five timepoints on either side of the query obtained 6.93 mm LE and 11.65 ms timing error, close to 6.96 mm and 11.81 ms for learned attention, with PSNR lower by 1.76 dB. Both averaging variants removed attention projections and had 1.99 million parameters compared with 3.57 million in the attention model. The results therefore describe these implemented variants, with changes to temporal mixing and parameter count occurring together.

## Encoder depth

The one-layer ViTESI increased LE by 0.58 mm (0.38 to 0.79 mm) against the six-layer control. The two-, three- and four-layer comparisons had LE intervals that included zero. Three layers achieved 6.90 mm LE and PSNR of 35.42 dB with 1.98 million parameters. The four-layer model had a timing-error increase of 3.71 ms (1.77 to 5.64 ms), demonstrating that similar LE can coexist with worse temporal reconstruction. Equivalence would require a prespecified margin and suitable uncertainty estimates.

## Parameter-matched architecture comparison

The 3.565-million-parameter CNN and the 3.566-million-parameter ViTESI obtained mean LE of 7.11 and 6.96 mm, respectively. The paired CNN–ViTESI LE difference was 0.14 mm (−0.08 to 0.37 mm). The CNN had 6.84 ms greater temporal error (4.51 to 9.26 ms) and PSNR lower by 3.06 dB. Parameter matching left differences in compute, receptive fields and architecture-specific training choices.

The 3.558-million-parameter LSTM improved mean localization error by 0.82 mm (95% interval 0.63 to 1.01 mm lower, rank-biserial effect −0.248, Holm-adjusted p = 7.76 × 10⁻¹⁵) and had a slightly lower nMSE. Its timing error was 14.47 ms higher (11.66 to 17.22 ms), and its PSNR was 5.28 dB lower. The LSTM retained its inherited gradient clipping at 1, while ViTESI and CNN used 0. The three compared runs used the same Kaggle image and package inventory.

| Model on the independent test set | Parameters (M) | Matrix FLOPs (G) | LE (mm) | AUC | nMSE | PSNR (dB) | Timing error (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViTESI | 3.566 | 4.955 | 6.96 | 0.823 | 0.00455 | 35.43 | 11.81 |
| CNN | 3.565 | 3.565 | 7.11 | 0.806 | 0.00689 | 32.37 | 18.65 |
| LSTM | 3.558 | 3.548 | 6.14 | 0.815 | 0.00429 | 30.15 | 26.28 |

## Sensitivity to source peak timing

The initial ViTESI experiment used a second, independent 2,000-example dataset with peaks distributed more widely through the evaluation window. Patches with peaks outside the training range of 89 to 487 ms had 12.3 ms greater timing error (7.0 to 18.0 ms), while the corresponding LE change was 0.23 mm (−0.23 to 0.68 mm). We use sample-cluster bootstrapping because patches from the same EEG example share a common input.

The follow-up scored the six-layer retrained ViTESI control and matched LSTM on the same local CUDA device. All 4,716 retained patches in the ordinary independent test set were inside the training peak range. The wide-peak dataset included 2,887 patches inside and 1,724 outside that range. On the wide-peak set, the outside-minus-inside timing difference was +14.59 ms for ViTESI (9.26 to 20.10 ms) and −14.74 ms for LSTM (−20.24 to −9.03 ms). LSTM timing error was 16.81 ms higher than ViTESI within the training range and 12.52 ms lower outside it. The paired difference in this timing penalty was −29.33 ms (−36.25 to −22.70 ms).

The outside-minus-inside LE difference was +0.25 mm for ViTESI (−0.20 to +0.68 mm) and −1.05 mm for LSTM (−1.48 to −0.62 mm). These are descriptive contrasts across the patch groups in the wide-peak test set. Model comparisons within each group are paired at the patch level, and the bootstrap resamples whole EEG examples. The change in relative timing accuracy across peak groups qualifies ViTESI's timing advantage on the ordinary test set.

## Interpretation and limitations

The largest attention-masking effects were confined to the first layer of the trained checkpoint. Retraining with local temporal mixing or reduced depth yielded similar mean LE in several comparisons. Under approximate parameter matching, ViTESI had the smallest temporal error and highest PSNR, while LSTM had the smallest LE. This metric-dependent ranking shows that parameter count alone cannot explain the observed performance. Differences in model operations and training choices limit any causal attribution to self-attention. The training results are initial single-seed evidence, and the simulated test sets constrain the interpretation to the assessed distributions and noise protocol.

Supporting records include the [fixed-averaging comparison](A2_RESULTS.md), [depth sweep](A4_RESULTS.md), [matched-model comparison](A5_RESULTS.md), [attention issue](https://github.com/Project-Synapse-AI/ViT-ESI-updated/issues/6) and [peak-timing issue](https://github.com/Project-Synapse-AI/ViT-ESI-updated/issues/5).

## Statistical appendix and figures

The initial seed-0 analysis contains 43 metric rows and 36 paired independent-test LE tests. The Wilcoxon tests use two-sided asymptotic p-values with ties and zero differences handled in the ranking. Holm correction covers the 36 tests together. The bootstrap intervals condition on the trained checkpoints, and the signed rank-biserial correlation records the direction and size of the ranked paired differences. An exported p-value of zero denotes numerical underflow. Training-seed standard deviations are unavailable with one seed.

The dense matrix FLOP estimates use the documented 500-timepoint counting convention. A1 masking still executes dense attention. The fixed-averaging estimates include the remaining dense projections and exclude the averaging operations. The reported times in the metric tables measure source timing error.

The complete metric table, paired test CSV, and plots are in `model_training/results/ablation/study/final/`, with verified copies under `SynapseAI-FYP/results/ablation/study/final/` on the mounted team drive. The A3 50 ms bin plots and paired peak-range contrasts are in `model_training/results/ablation/a3/comparison-final/`. Analysis entry points are [study_statistics.py](study_statistics.py) and [a3_compare.py](a3_compare.py).
