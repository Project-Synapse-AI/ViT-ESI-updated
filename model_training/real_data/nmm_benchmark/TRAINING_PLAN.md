# Training ViTESI on neural mass model data · PLAN, NOT APPROVED

Written on 28 December 2026, before any training. Only two tiny smoke tests were run (last section). Data: [TRAINING_DATA_PROPOSAL.md](TRAINING_DATA_PROPOSAL.md).

**Question:** does ViTESI 6L get better on neural mass model (NMM) spikes, and closer to DeepSIF, when its training continues on that kind of data?

## Runs

All start from the finished A4 6L weights (`532cbeee`, SEREEGA, no flips). This is the model M3 judged.

| Run | Continues on | Seeds | GPU hours each |
|---|---|---|---:|
| **NMM** | New NMM training foci | 0, 1 | 1.7 |
| **Control** | The same 6,000 SEREEGA cases as before | 0, 1 | 1.7 |

- **NMM minus control** tells whether *the NMM data* helped. **Control minus the start weights** tells what more training alone does.
- "NMM data" means the whole recipe: waveforms, grown patches, background and noise mix. These runs cannot say which part matters.
- The seed changes case order and noise. Both seeds share the same start weights, so they do not show the variation of training from zero.
- **Hours:** 30 epochs at A4's 160 s each on a T4, plus 0.3 h setup. Four runs and a Kaggle smoke test take **about 7 h. Cap: 8 h**, of about 15 h left until the renewal on 2 January.
- **Order:** smoke test, both seed 0 runs, then both seed 1 runs.

**Why not from zero, and why no 3L?** From zero takes 4.4 h or more per run and mixes two questions. 3L scored like 6L in M3 (AP .715 and .713), so it would double the hours for little.

## Fixed settings

| | |
|---|---|
| Training | 30 epochs of 6,000 cases, batch 8, Adam at a constant .0001, cosine loss, fresh optimiser. The rate is a tenth of A4's. **It has not been tested, and nobody here has fine-tuned before.** No other rate will be tried under this plan |
| Sign flips | **Off in all four runs.** 6L with flips trained badly at .001, and none of the short checks after it gave a healthy start. Flips would also be a second change next to the data |
| NMM cases | Half with one source, half with two (0 to 200 ms apart, the second at 50 to 100% scalp strength) |
| Noise | 5, 10, 15 or 20 dB, equally often. SEREEGA control: 5 dB, as before |
| Background | None, 15 dB or 5 dB, equally often |
| Patches | Grown with DeepSIF's published step, 48 mm falloff, as in M3 |

**Many windows from one focus are not independent.** Each focus is used equally often, whether it has 1 window or 20. Every use gets a new patch, position, noise and level. All results are one value per focus, and intervals are over foci.

## Validation

- Only the 30 validation foci: six cases each, at every background and noise level. A focus without a usable window drops out.
- **Each run keeps its epoch with the lowest validation loss.** The control uses the same cases, so both arms are chosen the same way.
- **Stop and report** if a gradient is not finite, or if no epoch of NMM seed 0 beats the start weights. Then seed 1 is not run.
- M3 may be shown later as a description only. No Geneva patients.

## M4 rule · opened once

M4 is opened only if the NMM runs beat the control in average precision (AP) on the validation foci, mean of both seeds. Otherwise it stays closed for a later model, and we report the validation result.

**Before opening:** commit the four weight hashes, the M4 cases and the hash of every input. **Cell:** one spike, grown patch, 15 dB background, largest EEG peak, mean of four noise levels, then of both seeds, one value per focus. Two-sided 95% t intervals over about 116 foci. Each seed is also shown alone.

| Question | Shown | Not shown |
|---|---|---|
| **A. Did NMM data help?** NMM minus control, AP | Interval entirely above 0 | Interval contains 0. Entirely below 0: it made the model worse |
| **B. Close to released DeepSIF?** NMM minus DeepSIF | AP interval above −.075 **and** distance interval below +1.5 mm | Any other result. Each margin is named as met, outside or undecided, as in M3 |

- **The margins in B were approved for M3 only. Using them again is a proposal for Dasun.** They still equal about a fifth of DeepSIF's lead over sLORETA (M3: .378 AP and 8.5 mm).
- A and B are separate claims. Both are reported, whatever they show. Recall, precision and marked regions always stand beside B.
- **B is hard to pass.** With M3's spread (.158), an 80% chance needs a true AP gap of .034 or less. In M3 it was .090.
- Pairs, small patches, other backgrounds, the start weights, sLORETA and the agreed secondary measures are descriptive. So is SEREEGA `test2k_s1`, which shows what was forgotten.

## What it cannot show

- M4 uses the same simulator, head model, noise levels and background levels as the new training data. DeepSIF was not tuned to these. A pass means "close when trained for this kind of test", not a better design and nothing about patients.
- M4 tests new simulations and foci, not unseen brain areas.
- **It does not solve the sign problem.** The new spikes peak positive too, although about 21% of the samples in a spike are negative.

**Possible next step, not part of this request:** the same pair from 3L *with* flips (`abcf2f56`), about 3.4 h. It matters for patients. It depends on the second 3L seed, which ends about 01:00 on 29 December. To be judged on M4 it must finish **before** M4 is opened.

## Dates

| | Earliest |
|---|---|
| Last simulations done | 29 December, evening |
| All data checked, private Kaggle upload (about 5 GB), smoke test | 30 December |
| Four runs, two at a time | 31 December |
| Validation read, M4 cases frozen | 1 January |
| M4 scored on the laptop | 2 January |
| **Result written** | **3 January** |

This needs approval by 30 December and a working Google login on 29 or 30 December. If the hours run out, new ones come on 2 January and the result moves to about 5 January. Eight days remain before 11 January.

## Ready now

Code: `nmm_training.py` (data), `finetune_nmm.py` (both arms), `test_nmm_training.py`. Still to do after approval: the Kaggle notebook, the full data build and the M4 cases.

- **13 tests pass** on the 33 of 68 training and validation archives finished so far (129 foci with data, 1,245 windows): shapes, scaling, noise and background levels, sensor and region order, split by focus, flips, same cases for any number of workers. One input equals the benchmark's own, byte for byte, at all 12 levels.
- **M3, development and M4 foci cannot be loaded.** The code refuses an archive or an index that holds one. The tests try this for all three groups.
- **Smoke tests on the laptop GPU:** both arms ran 2 epochs of 400 cases with 48 validation cases. Start weights: −.1402 in both. After 2 epochs: −.1470 for NMM and −.1407 for the control. This checks the code only and is **not a result**. The weights will not be used.
