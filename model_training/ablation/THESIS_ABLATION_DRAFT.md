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

_The matched-runtime LSTM results are pending. The November-image run completed and passed its standalone audit. A pinned October-image rerun is required for the primary comparison._

## Sensitivity to source peak timing

The initial ViTESI experiment used a second, independent 2,000-example dataset with peaks distributed more widely through the evaluation window. Patches with peaks outside the training range of 89 to 487 ms had 12.3 ms greater timing error (7.0 to 18.0 ms), while the corresponding LE change was 0.23 mm (−0.23 to 0.68 mm). We use sample-cluster bootstrapping because patches from the same EEG example share a common input.

_The paired recurrent follow-up is pending the matched-runtime LSTM checkpoint. The final comparison uses the six-layer retrained control and scores both models on both independent datasets._

## Interpretation and limitations

The largest attention-masking effects were confined to the first layer of the trained checkpoint. The retraining experiments show that local temporal mixing and reduced depth can retain similar localization performance in this simulated setting, while timing and signal reconstruction distinguish several variants whose mean LE is close. Parameter count alone is insufficient to describe these differences. The LSTM comparison is needed to complete the comparison of matched architectures. The training results are initial single-seed evidence, and the simulated test sets constrain the interpretation to the assessed distributions and noise protocol.

Supporting records include the [fixed-averaging comparison](A2_RESULTS.md), [depth sweep](A4_RESULTS.md), [matched-model comparison](A5_RESULTS.md), [attention issue](https://github.com/Project-Synapse-AI/ViT-ESI-updated/issues/6) and [peak-timing issue](https://github.com/Project-Synapse-AI/ViT-ESI-updated/issues/5).
