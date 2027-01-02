# Neural mass model training data · GENERATED

Written on 27 December 2026. Dasun approved generating the full version the same day: 392 foci, condition 0, five rounds, USD 35 in total. Training has its own plan and approval: [TRAINING_PLAN.md](TRAINING_PLAN.md).

**Done on 29 December 2026:** 392 foci, 0 problems. 12 foci (3.1%) have no usable window. 3,754 usable windows: 2,288 training, 300 validation, 1,166 M4.

**Two extra rounds approved on 30 December 2026:** the same 242 training foci with new brain settings, USD 40 for both, no new job after 12:00 on 2 January. Plans: `train_round_b.json` and `train_round_c.json`.

**Changed on 2 January 2027:** round b finished on 31 December. Dasun approved rounds c, d and e on 8 machines: USD 100 for b to e together, reserve included, and all machines off by 21:00 on 3 January. Same 242 training foci, new brain settings each time.

**Question it would answer:** does ViTESI get closer to DeepSIF when it is trained on the same kind of simulation? M3 could not tell, because ViTESI was trained on SEREEGA and DeepSIF on neural mass model data.

## Split rule

1. **No used focus.** The 240 M3 foci and the 12 development foci are never trained on, and neither is any signal from their runs. 742 of 994 foci remain.
2. **Reserve a new test first (M4).** Drawn with a fixed seed from the 392 unused foci within 10 mm of an M3 focus. It is committed before generation and never trained on.
3. **Distance rule for training and validation:** more than 10 mm from every M3 focus and every M4 focus. 350 foci pass for M3 alone. After drawing 120 M4 foci, **274 pass**. The full version was meant to have 280, so it shrinks to 272 (whole tasks of four). The rule and the draw were not changed.
4. Training, validation and M4 share no focus, run or seed. Split by focus, never by clip.

**What this rule cannot do.** It does not make the test areas new to the model. M3 patches together cover all 994 regions, so no training focus avoids them. With 19-region stand-in patches, 94% of the foci that pass the 10 mm rule still overlap some M3 patch by more than half (Dice above .5), and 92% do at 15 mm. The test therefore shows results on **new simulations and new foci, not on unseen brain areas**. The same is true of the current models, whose training covers the whole cortex.

## Two sizes

Based on M3 averages: 22.4 clips and 9.25 usable windows per focus, USD 0.057 of machine time per focus (assumed rates, bill not seen), and 7.7 to 9 foci per hour on the current quota of three VMs.

| | Smallest useful | Full |
|---|---:|---:|
| Training + validation foci | 100 + 20 | 242 + 30 |
| New test foci (M4) | 80 | 120 |
| Total foci | 200 | 392 |
| Usable windows for training + validation | about 1,100 | about 2,500 |
| Usable windows for M4 | about 740 | about 1,100 |
| Machine cost | about USD 11 | about USD 22 |
| **Hard cap**, with storage and download | **USD 20** | **USD 35** |
| Generation time | about 24 h | about 50 h |
| **Latest start** to finish by 31 December | 30 December, 10:00 | 29 December, 03:00 |

- Times include about an hour between rounds for checks and downloads, and leave 1 January free. The job template refuses launches after 30 December, so the last round must be submitted by then.
- The cap holds only if tasks are sent in rounds and each round's worst case fits, as in M3. If every task ran to its 3.5 h limit, either size would pass its cap.
- Each round needs a working Google login, which expired several times during M3.
- **80 test foci give an estimate, not a verdict.** M3 scored 232 foci and still left the average precision margin undecided.
- "Usable" follows the strict benchmark rule: one isolated spike, well inside the window. Training could accept more, but that would be a new rule to agree on.

## Rounds

The foci are drawn in [`train_foci.json`](../nmm_pilot/train_foci.json) by `train_foci.py`, with a fixed seed and M4 first. Tasks 0 to 49 are the smallest version. Every task belongs to one of the three splits, spread evenly, so stopping early leaves some of each.

| Round | Tasks | Foci done | Expected hours | Expected cost so far | Highest possible total, with USD 5 for storage and download |
|---|---|---:|---:|---:|---:|
| 1 | 0–25 | 104 | 12 | USD 6 | USD 21 |
| 2 | 26–49 | 200 | 11 | USD 11 | USD 26 |
| 3 | 50–73 | 296 | 11 | USD 17 | USD 32 |
| 4 | 74–89 | 360 | 7 | USD 20 | USD 32 |
| 5 | 90–97 | 392 | 4 | USD 22 | USD 32 |

The last column assumes every task in that round hits its 3.5 h limit and earlier rounds cost what M3 tasks did (USD 0.24 per task, rounded up). Before each round, the real cost so far replaces that estimate, and a round that no longer fits is made smaller.

The draft recommended the smallest version, and only if someone can do the training in January. The full version was chosen.

## What the training would need

- **Code:** `train_nmm.py` reads the old Kaggle files with their inherited patches. It needs a loader for these clips with grown patches, background and noise. This is not written, and needs a small smoke test first.
- **GPU time:** the 6L model took 4.4 hours on one Kaggle T4 for 6,000 samples and 100 epochs (A4 record). At the same number of samples per epoch, expect about the same per run. The time on the local 6 GB GPU has not been measured.

| Runs | GPU hours |
|---|---:|
| Three versions, one seed: neural mass data only, SEREEGA then fine-tuned, both mixed | about 13 |
| The same with three seeds | about 40 |

- **Few different spikes:** 100 foci give about 900 different training waveforms. Patch, noise and background can be varied on top, but that does not add new waveforms, so overfitting is a real risk.
- **By 11 January:** three one-seed runs are realistic if generation finishes by 31 December and the loader is ready by about 4 January. Present them as preliminary. Three seeds plus a full M4 comparison is not realistic by then.

## Which test would judge it

- **M4 judges it.** Foci, cases, margins and the wording for each outcome are committed before any scoring, and M4 is scored once. Validation foci choose the checkpoint.
- **M3 has been seen, and it is the reason for this training.** A retrained model may be shown on M3 as a description, next to the current models.
- On M3 it **could** show whether the gap to DeepSIF gets smaller on the same inputs.
- On M3 it **could not** support "close to DeepSIF", pass the M3 margins, or replace the published M3 result.
- M4 is still the kind of simulation that both DeepSIF and the retrained ViTESI know. A better score would not show better results on patients. Also check SEREEGA `test2k_s1`, to see what is lost there.

## Open question: the sign of the spike

ViTESI's SEREEGA training pulses are all positive. **The neural mass clips are positive too:** in all 1,258 M3 single-spike cases, the source is positive at the largest EEG peak, at 96% to 100% of its maximum. After the peak it swings negative, by a median of 34% of the peak.

- The detector only looks for positive peaks, so this is partly built in.
- New clips would therefore **not** answer the sign question. Randomly flipping the sign of source and EEG together during training would, at no extra simulation cost. It should be a separate run, so its effect can be told apart from the new data.

## If the date is missed

Generation uses CPUs only, so it does not strictly need Google Cloud. Running it on Kaggle or on the laptop has not been tested for this many foci.

## Decisions needed

1. ~~Generate or not, which size, and the spending cap.~~ Full version, USD 35.
2. Who builds the loader and runs the training in January.
3. ~~The 10 mm rule and the number of M4 foci.~~ 10 mm and 120 foci, as drawn.
