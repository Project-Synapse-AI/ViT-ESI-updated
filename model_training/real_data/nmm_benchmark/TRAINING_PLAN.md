# Training ViTESI on neural mass model data · STEPS 1 AND 2 AGREED, STEP 3 AND M4 NOT APPROVED

Written on 28 December 2026, before any training. Only short smoke and timing tests were run (last section). Data: [TRAINING_DATA_PROPOSAL.md](TRAINING_DATA_PROPOSAL.md).

## What Dasun approved on 30 December 2026

In chat, before any training: "approve the two extra NMM rounds (USD 40 limit) and tonight's training, steps 1 and 2 only."

- **Approved:** the learning rate check (step 1) and the two 6L pairs (step 2), on the 2,288 training windows that exist now.
- **Not approved:** step 3 (the 3L pair), opening M4, and using the M3 margins again. `m4_inputs.py` reads the title above and stays locked.
- **The two extra rounds** ([plans](../nmm_pilot/extra_rounds.py), same 242 training foci, new brain settings) do not enter these runs.

**Question:** does ViTESI 6L get better on neural mass model (NMM) spikes, and closer to DeepSIF, when its training continues on that kind of data?

## Runs

All on the same laptop, one after the other. "Pair" means one NMM run and one control.

| Step | Start weights | Runs | Laptop time |
|---|---|---|---:|
| 1. Learning rate check | 6L `532cbeee` | 4 short ones, 3 epochs | 0.5 h |
| **2. Main test** | **6L `532cbeee`** (SEREEGA, no flips, judged in M3) | 2 pairs, seeds 0 and 1 | 2.7 h |
| 3. Secondary, only if allowed below | 3L **with sign flips** `abcf2f56` | 1 pair, seed 0 | 1.3 h |

- **NMM** continues on the new NMM training foci. **Control** continues on the same 6,000 SEREEGA cases as before, for the same number of steps.
- **NMM minus control** tells whether *the NMM data* helped. **Control minus the start weights** tells what more training alone does.
- "NMM data" means the whole recipe: waveforms, grown patches, background and noise mix. These runs cannot say which part matters.
- The seed changes case order and noise. Both seeds share the same start weights, so they do not show the variation of training from zero.
- **Step 3 runs only if the second 3L seed on SEREEGA holds**, by the rule in `SIGN_FLIP_6L_CHECK.md` (`de2b788`, written before its result): mean distance error at most 7.90 mm on `test2k_s1`, and at most 5 mm from strongest region to source for one-source cases, each for the EEG as recorded and upside down. It must finish before M4 is opened.
- Not from zero: that takes far longer and mixes two questions.

## Learning rate check · rule written before the runs

Rates **.0001 and .0003**, both arms, 3 epochs, seed 2 (not used in the real runs), full validation set. Read the validation loss after epoch 3.

1. A rate is out if a gradient is not finite, or if the NMM run is not better than the start weights.
2. If both rates remain, take the one with the lower NMM loss. If they differ by less than .002, take .0001.
3. **Protect the control:** if .0003 is chosen but makes the control more than .002 worse than the start weights, and .0001 does not, both arms take .0001. If .0001 is out by point 1, stop and report. A control damaged by its rate would make the NMM data look better than it is.
4. If no rate remains, stop and report.

**Both arms and both models always use the same rate. It is then locked. No third value.** Three epochs favour the faster rate, but each run later keeps its best epoch, which limits the harm. The check is done on 6L only.

## Fixed settings

| | |
|---|---|
| Training | 30 epochs of 6,000 cases, batch 8, Adam at the constant rate chosen above, cosine loss, fresh optimiser |
| Sign flips | **6L: off.** 6L with flips trained badly at .001, and none of the short checks after it gave a healthy start. **3L: on in both arms**, EEG and source turned together with a chance of one half. Its validation cases are half turned |
| NMM cases | Half with one source, half with two (0 to 200 ms apart, the second at 50 to 100% scalp strength) |
| Noise | 5, 10, 15 or 20 dB, equally often. SEREEGA control: 5 dB, as before |
| Background | None, 15 dB or 5 dB, equally often |
| Patches | Grown with DeepSIF's published step, 48 mm falloff, as in M3 |

**Many windows from one focus are not independent.** Each focus is used equally often, whether it has 1 window or 20. Every use gets a new patch, position, noise and level. All results are one value per focus, and intervals are over foci.

## Validation

- Only the 30 validation foci: six cases each, at every background and noise level. A focus without a usable window drops out.
- **Each run keeps its epoch with the lowest validation loss.** The control uses the same cases, so both arms are chosen the same way.
- **Stop and report** if a gradient is not finite, or if no epoch of 6L NMM seed 0 beats the start weights. Then nothing further is run.
- **An interrupted run starts again from its first epoch.** Its cases do not depend on when it runs.
- M3 may be shown later as a description only. No Geneva patients.

## M4 rule · opened once

**A model passes validation** if its NMM runs beat its own control in average precision (AP) over the validation foci (6L: mean of both seeds). Read only after all planned runs have finished.

| 6L | 3L with flips | What happens |
|---|---|---|
| Passes | Passes | M4 is opened. Both are scored in the same session |
| Passes | Fails or was not run | M4 is opened for 6L only. 3L is reported on validation only |
| Fails | Passes | **M4 stays closed.** 3L is reported on validation. Opening M4 for 3L alone needs a new written plan and Dasun's yes |
| Fails | Fails or was not run | M4 stays closed for a later model |

**Before opening:** commit all weight hashes, the M4 cases and the hash of every input. **Cell:** one spike, grown patch, 15 dB background, largest EEG peak, mean of four noise levels, then of both 6L seeds, one value per focus. Two-sided 95% t intervals over about 116 foci. Each seed is also shown alone.

| Question | Shown | Not shown |
|---|---|---|
| **A. Did NMM data help?** NMM minus control, AP | Interval entirely above 0 | Interval contains 0. Entirely below 0: it made the model worse |
| **B. Close to released DeepSIF?** NMM minus DeepSIF | AP interval above −.075 **and** distance interval below +1.5 mm | Any other result. Each margin is named as met, outside or undecided, as in M3 |

- **The margins in B were approved for M3 only. Using them again is a proposal for Dasun.** They still equal about a fifth of DeepSIF's lead over sLORETA (M3: .378 AP and 8.5 mm).
- **6L is the main test.** A and B are separate questions, each with its own 95% interval. Both are reported, whatever they show.
- **3L is secondary and always labelled so.** Its A counts as a claim only if 6L's A is shown, and its B only if 6L's B is shown. Because of this fixed order, no further correction is made. Otherwise 3L is "for information only".
- 3L and 6L are not compared with each other: depth, flips and number of seeds all differ. 3L on upside-down M4 inputs is descriptive.
- NMM minus the start weights always stands beside A. If only the control got worse, A is not reported as "the data helped".
- Recall, precision and marked regions always stand beside B.
- **B is hard to pass.** With M3's spread (.158), an 80% chance needs a true AP gap of .034 or less. In M3 it was .090.
- Pairs, small patches, other backgrounds, the start weights, sLORETA and the agreed secondary measures are descriptive. So is SEREEGA `test2k_s1`, which shows what was forgotten.

## What it cannot show

- M4 uses the same simulator, head model, noise levels and background levels as the new training data. DeepSIF was not tuned to these. A pass means "close when trained for this kind of test", not a better design and nothing about patients.
- M4 tests new simulations and foci, not unseen brain areas.
- **It does not solve the sign problem.** The new spikes peak positive too, although about 21% of the samples in a spike are negative. Only the 3L pair learns both signs.

## Dates and what the laptop needs

| | Earliest | Laptop |
|---|---|---|
| Last simulations done | 29 December, evening | Online |
| Data downloaded, checked and built. M4 inputs built and hashed, not scored | 30 December, morning | About 1.5 h, CPU and internet |
| **Steps 1 to 3** | **30 December** | **About 4.5 h of GPU, plan for 6 h.** Without step 3: 3.2 h, plan for 4.5 h |
| Validation read, hashes committed | 30 or 31 December | A few minutes |
| M4 scored, if opened | 31 December | About 2 h of GPU, estimated from M3 |
| **Result written** | **1 January** | |

**During the runs the laptop must be** plugged in, awake (no sleep or restart) and with this session open. **At least 9 GB of memory must be free before each run**, so close browsers and other heavy programs. No other GPU work, games or video editing. Light use is fine. About 10 GB of disk space is needed (95 GB is free).

- **It can be split.** Every run takes about 40 minutes, and pauses between runs do no harm. Overnight works too.
- Needs approval by 30 December for these dates, and a working Google login for the last download. Ten days remain before 11 January.
- **Backup: Kaggle.** If the laptop fails, *all* runs of a pair are repeated there, never one arm alone. That takes about 7 h for step 2 (about 15 h left until 2 January) and a private upload of about 5 GB, so it would need its own yes.

## Ready now

Code: `nmm_training.py` (data), `finetune_nmm.py` (both arms), `validation_ap.py` (which model passes validation), `m4_inputs.py` (M4 cases) and their tests. Still to write: the M4 scorer needs an option to load the new weights.

- **AP on the validation foci** decides on the same kind of cell as M4: 15 dB background, largest EEG peak, mean of four noise levels. The script reads the runs only when all planned ones are finished, and equals the frozen #44 scorer.
- **M4 cases** come from M3's own case builder with a new seed, 20261230. It refuses to run until this plan is marked approved. Tested on 20 validation foci only: 3,360 inputs, all checks passed. No M4 case exists yet.
- **One M4 focus, 993, has no published amplitude scale** and gets the median. This only affects pairs at native amplitude, which are descriptive.
- **14 data tests pass** on the 33 of 68 training and validation archives finished so far (129 foci with data, 1,245 windows): shapes, scaling, noise and background levels, sensor and region order, split by focus, flips, same cases for any number of workers, and only the original 6,000 cases in the control. One input equals the benchmark's own, byte for byte, at all 12 levels.
- **M3, development and M4 foci cannot be loaded.** The code refuses an archive or an index that holds one. The tests try this for all three groups.
- **Smoke tests on the laptop GPU:** both arms ran 2 epochs of 400 cases with 48 validation cases, at .0001. Start weights: −.1402 in both. After 2 epochs: −.1470 for NMM and −.1407 for the control. This checks the code only and is **not a result**. The weights will not be used.
- **Timing on the laptop**, two epochs of 1,600 cases each, second epoch scaled to 6,000 cases. The losses of these runs were not read.

| 6L | Loader workers | Training + validation per epoch | 30 epochs, with start-up | Lowest free memory | GPU memory |
|---|---:|---:|---:|---:|---:|
| NMM | 2 | 53 + 14 s | about 37 min | 3.8 GB | 2.1 of 6 GB |
| Control | 4 | 56 + 14 s | about 38 min | 3.3 GB | 3.0 of 6 GB |

With two workers the control takes about 155 s per epoch, so it needs four. 3L with flips ran in both arms (400 cases) and also fits, with 3.0 GB left at the lowest.
