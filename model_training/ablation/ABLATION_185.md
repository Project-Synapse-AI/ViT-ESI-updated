# The five ablations with 185 electrodes

Same protocol as the 75-electrode study (`FROZEN_DATASETS.md`, #4-#7): 1 s at 500 Hz, 5 dB white noise, 6,000 / 2,000 split (seed 0),
batch 8, one GPU, FP32, Adam 1e-3, cosine loss, 100 epochs, validation-loss checkpoint, scored on `test2k_s1`.

**What differs from 75:** the electrode layout and the leadfield. The 185 leadfield is average-referenced (and comes from a different
head-model build); the 75 one is not. So a 75-vs-185 difference is not purely the electrode count. Comparisons within 185 are unaffected.

**Data:** same generator settings and seeds. All 12,000 samples have the same simulated sources as the 75-electrode sets
(checked against their fingerprints); only the EEG differs. References: `data_generation/fingerprints/185/`.
Average-referenced EEG sums to zero, so the fingerprint check treats two sums that are both zero up to rounding as equal; all other
statistics keep the 1e-6 tolerance, and the rule never applies to the 75-electrode EEG.

**Kaggle image:** the standard image (torch 2.11.0+cu130). The 75-electrode runs used torch 2.11.0+cu128; that pinned image also runs, but one job waited about an hour in the queue for it. Use the same image for all nine jobs.

**Sizes matched to the 185-input ViTESI (3,593,698 parameters):** CNN width 1873 (3,594,287, +0.016%), LSTM hidden size 285 (3,596,700, +0.084%).
Global and local averaging have 2,014,690 parameters. `test_185_matched.py` checks the matched sizes at the start of every 185 job.

## Jobs
All use `python kaggle/push_job.py --job full --electrodes 185 ...`, with `--train-args` and `--eval-args` set to the same model flags.

| Test | Job | Extra flags |
|---|---|---|
| Reference + A1 + A3 | ViTESI, 6 layers | `--widepeak --a3 --a1` |
| A2 | global average | `-vit_mixer mean` |
| A2 | local average | `-vit_mixer window -vit_window_radius 5` |
| A4 | depth 1, 2, 3, 4 | `-vit_depth N` |
| A5 | CNN | `--model 1DCNN`, `-inter_layer 1873 -kernel_size 5` |
| A5 + A3 | LSTM | `--model LSTM --widepeak --a3`, `-lstm_hidden_size 285` |

`--epochs N` shortens every full job; use one value for all nine. Run a `--job smoke` on Kaggle first.
The `a2/a4/a5_compare.py` scripts are pinned to the 75-electrode runs and must not be used on these.
