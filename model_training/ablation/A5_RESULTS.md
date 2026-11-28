# A5 parameter-matched architecture results

The initial seed-0 comparison is complete. The matched LSTM localized more accurately than six-layer ViTESI and had larger timing error and lower PSNR. The matched CNN's localization difference was small on these evaluation samples. Both matched alternatives had larger timing error and lower AUC and PSNR than ViTESI.

## Models and evaluation

ViTESI, CNN and LSTM trained for 100 epochs on the frozen 6,000/2,000 split of `train8k_s0`. The protocol used batch size 8, Adam with learning rate 0.001, cosine loss, linear normalization, 5 dB white-noise EEG, seed 0 and validation-loss checkpoint selection. All used one Tesla T4, FP32, four pinned persistent workers and prefetch factor 1. LSTM inherited gradient clipping at 1. ViTESI and CNN used 0.

The six-layer ViTESI control used source `2f4068eefb2e90345d3332bf856db130bfc402e1`. CNN and LSTM used `c5706f169bcda3d0693a17ce0d549bbd86660f8e`. CNN width 2,604 and LSTM hidden size 295 were selected from trainable parameter counts. The CNN retained its kernel size of 5 and bias-free projections. The LSTM retained its two bidirectional layers and dropout of 0.2.

Both evaluation sets contained 2,000 examples and used the same sample IDs and noise seeds across models. The held-out set selected checkpoints. The independent `test2k_s1` set was separate from model selection.

| Model | Parameters | Matrix FLOP estimate per example | Training seconds | Selected epoch |
|---|---:|---:|---:|---:|
| ViTESI | 3,565,538 | 4,955,392,000 | 15,957.178 | 100 |
| CNN | 3,564,876 | 3,564,876,000 | 15,960.486 | 99 |
| LSTM | 3,557,700 | 3,548,260,000 | 18,308.284 | 84 |

The estimates include dense matrix and convolution products over 500 timepoints. They include the two attention products and both LSTM directions and layers. Bias addition, normalization, activation, softmax, recurrent pointwise operations and data transfer are excluded. Epoch numbering in the table starts at 1.

## Metric means

| Dataset | Model | LE (mm) | AUC | nMSE | PSNR (dB) | Timing error (ms) |
|---|---|---:|---:|---:|---:|---:|
| Held-out | ViTESI | 7.03977 | 0.820640 | 0.00471633 | 35.4371 | 11.40958 |
| Held-out | CNN | 7.20424 | 0.802196 | 0.00710188 | 32.3714 | 20.38850 |
| Held-out | LSTM | 6.47540 | 0.809526 | 0.00438465 | 30.0753 | 28.33575 |
| Independent | ViTESI | 6.96316 | 0.823210 | 0.00454612 | 35.4284 | 11.81350 |
| Independent | CNN | 7.10661 | 0.805955 | 0.00689362 | 32.3662 | 18.65375 |
| Independent | LSTM | 6.13907 | 0.814744 | 0.00428804 | 30.1507 | 26.28075 |

## Paired differences on the independent set

Each entry is the matched model minus ViTESI. The 95% intervals use 5,000 paired sample-bootstrap draws and describe variation across evaluation samples for these particular checkpoints.

| Metric | CNN difference [95% interval] | LSTM difference [95% interval] |
|---|---:|---:|
| LE (mm) | +0.14344 [−0.08041, +0.36535] | −0.82410 [−1.00938, −0.63194] |
| AUC | −0.01725 [−0.01935, −0.01524] | −0.00847 [−0.01033, −0.00665] |
| nMSE | +0.002348 [+0.002158, +0.002550] | −0.000258 [−0.000379, −0.000133] |
| PSNR (dB) | −3.062 [−3.176, −2.942] | −5.278 [−5.396, −5.159] |
| Timing error (ms) | +6.840 [+4.507, +9.264] | +14.467 [+11.657, +17.223] |

These comparisons hold approximate parameter count fixed. Receptive fields, compute, architecture and LSTM gradient clipping differ. A single training seed constrains inference about repeatability across training runs.

## Runtime and audit

The primary A5 comparison uses the same immutable Kaggle image for all three models, Python 3.13.15, PyTorch 2.11.0+cu128 and CUDA 12.8. The package inventory matched exactly. The managed host Linux kernel differed between the ViTESI control and the two baselines. This limits interpretation of measured training duration.

Kaggle initially ran LSTM on a newer image with Python 3.13.16 and PyTorch 2.11.0+cu130. The October-image smoke and full rerun passed the CUDA checks, frozen-data verification, 100-epoch checks, paired data compatibility and checkpoint audits. Both LSTM runs produced the same selected weight file and byte-identical per-sample CSVs on both datasets. The pinned run supplies the primary A5 comparison. [Pinned LSTM run](https://www.kaggle.com/code/dasunwijethunga/a5-lstm295-workers4-s0-october-image) · [November-image run](https://www.kaggle.com/code/dasunwijethunga/a5-lstm295-workers4-s0)

| Checkpoint | Selected weights SHA-256 |
|---|---|
| ViTESI | `532cbeee32130b0c6145c42f676177f06aca509e4ecf5eef3ae09ac764997ca6` |
| CNN | `7aa658ae216a340b4fbe3c83494edbea41d38d49fdbce2a594857de7b4cffd45` |
| LSTM | `e200a02141b8b03d9b8769bdb1e8ac8f8d211540f43870ea3ede455bed2c3906` |

The complete tables, provenance JSON and figures are under `model_training/results/ablation/a5/comparison-final/`. Drive copies under `SynapseAI-FYP/results/ablation/a5/comparison-final/` and `SynapseAI-FYP/checkpoints/ablation-A5/lstm295-workers4-s0-october-image/` passed SHA-256 read-back verification on the mounted drive.

```powershell
$base = 'model_training/results/ablation'
python model_training/ablation/a5_compare.py --control "$base/a4/depth6-workers4-s0/download/out" --cnn "$base/a5/cnn2604-workers4-s0/download/out" --lstm "$base/a5/lstm295-workers4-s0-october-image/download/out" --out "$base/a5/comparison-final"
```
