# M3 draft · held-out NMM test · for review, not approved to run

> **Scored on 27 December 2026.** ViTESI 6L is not shown to be close to DeepSIF: one of two margins met. See the [results](M3_RESULTS.md). The plan below is kept as it was.

**Two sizes are on the table.** 80 new foci (about USD 6.50) measure the difference well. [240 foci](#option-with-240-foci) (about USD 19) are needed for a likely verdict on closeness if 6L is slightly worse, as the benchmark suggests. Both use one simulation run per focus and condition 0 only.

## Why 80 foci

The spread between foci decides how many we need. From M2-R, the 6L minus DeepSIF difference per focus (12 singles, four SNRs averaged):

| Measure | Spread (SD) | Foci for ±.05 (±1 mm for distance) | Expected 95% half-width at 72 foci |
|---|---:|---:|---:|
| Average precision | .183 to .217 | 54 to 75 | .043 to .051 |
| Recall | .206 | 68 | .048 |
| Precision | .181 | 53 | .043 |
| Distance error | 2.77 mm | 32 | 0.65 mm |

80 foci leave room to lose eight. The 72 or more that remain also give 36 or more pairs with no shared focus. The six pairs at 0 ms and equal amplitude differed by +24 recall points (SD 36), so 36 pairs give about ±12 points.

**This is rough.** With 12 foci the true AP spread could be as high as .37, which would need 212 foci for ±.05. It also assumes roughly normal differences. The spread with background was measured afterwards, see the update below.

## What result would count as "close to DeepSIF"?

**Final. Agreed by the team and approved by Dasun on 23 December 2026**, after generation started and before any M3 scoring. They apply to single spikes on grown patches with 15 dB background. The margins were written before the larger 12-foci benchmark was scored, but after seeing M2-R. The benchmark cannot confirm the claim because its foci were already examined.

**Rule for the margins:** a model may give up at most about a fifth of DeepSIF's lead over sLORETA. In M2-R (12 singles, grown patches, foreground only) that lead was .35 in average precision (AP) and 8.1 mm in symmetric distance.

| Measure | Margin | Passes when the 95% interval for ViTESI minus DeepSIF | Reason |
|---|---:|---|---|
| AP | .075 | stays above −.075 | 21% of the lead |
| Symmetric distance | 1.5 mm | stays below +1.5 mm | 19% of the lead, and far below the 11 mm typical spacing of touching regions |

- **Where:** M3 single spikes, grown patches, `bg15`, scored at the largest observed EEG peak (`eeg_peak` in the #44 protocol), mean over the four SNRs, one value per focus. Intervals are two-sided 95% t intervals over foci.
- **Claim:** "close to DeepSIF" needs **both** measures to pass, so no correction for two tests is needed. One pass is reported as one pass, not as closeness.
- **Order:** 6L minus DeepSIF first. 3L minus DeepSIF is the planned second test, and counts as a claim only if 6L passes.
- **Precision and recall always appear together**, with the number of regions marked. M2-R had 6L at +12 points precision and −19 points recall, so either one alone would mislead. They have no margin. **Any claim that 6L is close must state the recall gap beside it**, because 6L was 17 points lower in the 12-foci benchmark. A pass must be described as a similar overall ranking and distance, not the same behaviour.
- **Failed estimates:** if a model marks no regions, distance is undefined. Count these, and use the largest distance any model scored on that input set.
- Pairs, patch size 10 and the other backgrounds are reported with intervals but carry no claim.
- **Tables** show precision, recall, F1 (`map_f1`), symmetric distance and regions marked together.

**How each outcome will be read** was written before scoring: [M3_INTERPRETATION.md](M3_INTERPRETATION.md). `m3_report.py` builds the tables, figures and matching paragraph.

### Agreed secondary measures

Added on 24 December 2026, before any M3 scoring. The evaluation protocol of 17 December lists them for simulated data. They carry **no margin and no claim**, and nothing above changes. That protocol lists symmetric distance as secondary; it stays one of our two tests here.

All are scored at the largest EEG peak against the union of the true patches. Values average SNRs, then windows, then foci. Intervals are 95% bootstrap intervals over foci (10,000 draws).

| Measure | Definition | Source |
|---|---|---|
| AUC and AUPRC | Ranking of all 994 regions | Committed scorer |
| Peak distance | Straight line from the strongest region to the nearest true region, 0 if inside | Committed scorer |
| Energy fraction | Sum of squared values inside the truth / total. Chance is the truth's share of the cortical surface; the share of regions is shown too | Fraction from the committed scorer, surface share new |
| Wasserstein distance and skill | Exact cost of moving the scaled map onto a uniform truth, along the cortical region graph. Skill = 1 − cost / cost of a flat map | New |
| Dispersion | √(Σ d²x² / Σ x²), where x is the map and d the straight line to the nearest true region | New |
| Permutation null | The map's values scrambled over regions, truth in place, one fixed permutation | New for the distances, same as the scorer's shuffled labels for the rest |

Region graph: the atlas neighbour list, link length = distance between region centres. The hemispheres are joined where two regions are each other's nearest region on the other side (39 links). [agreed_measures.py](../agreed_measures.py) has the details. `m3_measures.py` computes them from saved maps after the main report, so they cannot delay or change it.

### Test cases

Fixed on 24 December 2026 in `m3_inputs.py`, before any M3 scoring. They follow the [12-foci benchmark](README.md#cases): the same seven conditions, three backgrounds, four SNRs and up to six usable windows per focus. Three things differ or had to be settled:
- **Seed** 20261227.
- **One round of pairs**, so no two pairs share a focus and the intervals stay simple.
- **Patches** for the new foci come from the same published DeepSIF growing step. The 48 mm falloff stays fixed, although that script redraws it on each run. Every focus has at least 10 valid patches.

If all planned foci have a usable window, there are 120 pairs. A focus without one is reported and left out.

`m3_summary.py` makes the tables and applies the margins. A rehearsal on the 12 development foci reproduced all 98,304 published benchmark scores exactly. Scoring all of M3 should take about two hours, and finished parts are kept if it is interrupted.

### Pair rules

Decided on 23 December 2026, **after the 12-foci results were seen** and before any M3 scoring. This follows the 17 December protocol, which takes event time from the EEG.

| Pair | Main rule | Shown beside it |
|---|---|---|
| 0 ms (simultaneous) | `eeg_peak`: one frame at the largest EEG peak, against both patches | |
| 50 ms or more (staggered) | `eeg_peaks`: maps at every clear EEG peak combined, against both patches. Uses the EEG only | `event_0.5`: each spike at its known time |

- `eeg_peaks` combines several maps, so it has no average precision. Compare precision, recall, F1 and symmetric distance.
- Show how many EEG peaks were found. In the 12-foci benchmark at 15 dB, 24% of 50 ms inputs gave only one peak, so a spike can be missed there because of the rule and not the model.
- `shared_protocol.py` describes these rules since e802b40. Only its description changed, so scores made with 81d58d2 stay valid. [Correction on #44](https://github.com/Project-Synapse-AI/ViT-ESI-updated/issues/44#issuecomment-8001875004).

**Chance of passing with 72 foci** (20,000 simulated studies using the M2-R means and spread)

| If the truth is | AP | Distance | Both, 6L | Both, 3L |
|---|---:|---:|---:|---:|
| No difference | 82% | 99% | 82% | 92% |
| The M2-R difference (AP −.044 for 6L, −.051 for 3L) | 22% | >99% | **22%** | **19%** |
| No difference, spread 1.7 times larger | 39% | 76% | 39% | 49% |

AP and Distance columns are for 6L. **AP decides the outcome.** If 6L really is .044 worse, as M2-R suggested, 72 foci will probably not show closeness, and even 120 foci pass only a third of the time. A margin of .10 would raise that to 59% at 72 foci, but gives away 28% of the lead. We do not recommend choosing the margin for that reason.

## Update after scoring the 12-foci benchmark

The margins above are unchanged. [Results](RESULTS.md).

With 15 dB background, the AP difference varies by .175 between foci (6L) and .163 (3L), a little less than in M2-R. **80 foci still fits.** 50 foci would give ±.05, or 138 if the true spread is at the top of its uncertainty. At 72 foci the expected half-widths are ±.041 AP, ±0.54 mm, ±4.3 points recall and ±3.3 points precision.

| Chance that both measures pass, 6L | 72 foci | 80 foci | 120 foci |
|---|---:|---:|---:|
| No true difference | 95% | 97% | >99% |
| The benchmark difference (−.043 AP, +0.20 mm) | 34% | 38% | 52% |
| No true difference, spread 1.7 times larger | 56% | 62% | 78% |

**The decision this leaves:** 80 foci measures the difference well but will probably not show closeness if 6L is really .043 worse. An 80% chance in that case needs about 235 foci, roughly USD 19 and 30 hours at the rates below. Choose 80 if an estimate with its interval is enough, and 240 if the team wants a verdict against the margins.

## Why one condition

| | Condition 0 | Condition 1 | Condition 2 |
|---|---:|---:|---:|
| Usable windows in M1 and M2 | 111 | 4 | 7 |
| Foci with at least one | 12 of 12 | 3 of 12 | 5 of 12 |

Conditions 1 and 2 used two thirds of the compute for 9% of the usable windows. New foci add independent evidence, extra conditions barely do. The cost is that M3 covers a single input setting (mean .087, noise factor 1.0), so results apply to that setting.

No focus of 12 had zero yield, but that only rules out zero-yield rates above about 22%. In that worst case 80 foci leave 62, or about ±.055 on AP.

## Run plan

- **Foci:** drawn with a fixed seed, balanced by hemisphere, excluding the 12 used so far. List committed before launch.
- **Seed:** new master seed 809164923. Each focus gets its own derived seeds, one run per focus.
- **Tasks:** 20 tasks of four foci. Three VMs at once (two E2, one N2) fit the 12-CPU limit recorded in M2.
- **Time:** M2 took about 4.0 to 4.4 hours per four foci for three conditions, so about 1.5 hours for one including setup. Seven waves take about 10.5 hours, plus checks between waves.

| Cost | Basis | USD |
|---|---|---:|
| VMs | 30 h, two thirds at $0.134/h and one third at $0.194/h | 4.60 |
| Boot disks and IP addresses | 30 h at about $0.015/h, assumed | 0.45 |
| Storage | About 32 GB raw plus clips, one month at $0.020/GB | 0.70 |
| Download | About 4 GB of clips at $0.12/GB | 0.50 |
| **Total** | | **about 6.25, say 6.50** |

M2 rates are reused and the actual M1/M2 bill was never checked. Existing results (15.8 GB) add about $0.32 a month. For comparison, 80 foci with all three conditions would take about 30 hours and USD 16 to 17.

## Option with 240 foci

Prepared because 80 foci would probably end undecided if 6L really is .043 worse on AP. **240 foci with a USD 30 limit was [approved on 23 December](https://github.com/Project-Synapse-AI/ViT-ESI-updated/pull/43#issuecomment-7997757199).** Settings: `nmm_pilot/m3_foci.json` (foci and seed), condition 0, 3.5 hours per task. Scoring will use `shared_protocol.py` from 81d58d2, after all foci are verified. The margins, the [pair rules](#pair-rules) and the scorer (calculations 81d58d2, description e802b40) are final. Foci cannot be added after seeing model differences, so the size has to be chosen now.

| | 80 foci | 240 foci |
|---|---:|---:|
| Expected AP half-width | ±.039 | ±.022 |
| Chance of passing both margins if 6L is .043 worse | 38% | 81% |
| Tasks of four foci | 20 | 60 |
| Machine time (three VMs, two E2 and one N2) | 9.7 h | 29 h |
| Realistic total with checks between rounds | 11 to 13 h | 32 to 36 h |
| VMs | $4.49 | $13.52 |
| Boot disks and addresses, assumed rate | $0.44 | $1.32 |
| Storage for one month | $0.81 (40 GB) | $2.42 (121 GB) |
| Download of results | $0.50 (4.2 GB) | $1.51 (12.6 GB) |
| **Estimated total** | **$6.24** | **$18.76** |
| Suggested spending limit | $10 | $30 |

**Where the figures come from.** Raw output is 398 MB per focus for one condition, from the M1 and M2 manifests. Clips average 52 MB per focus, stored twice (library and archive) and downloaded once. Task times are a third of the measured M2 simulation time plus six minutes of setup: 1.44 and 1.63 h on E2. The N2 time (1.33 h) is scaled from a three-focus run, so it is less certain. The actual M1 and M2 bill, the disk and address rates and the remaining credit are still unchecked.

**Time limit and spending check.** Each task may run 3.5 hours: 3,600 s for setup and archiving, 9,000 s for generation. All setup time limits add up to 3,180 s, the slowest measured setup took 1,226 s, and archiving took about a second. Generation should take 4,700 to 5,200 s on E2, so it can run about 70% slower before a task is lost. The table adds the cost so far, the worst case of the round (every task at 3.5 hours) and $4 kept for storage and download.

| Round | Tasks (E2 + N2) | Spent before, expected | Worst case of the round | Total to compare with the limit |
|---|---|---:|---:|---:|
| 1 | 1 + 0 | $0.00 | $0.52 | $4.52 |
| 2 | 3 + 2 | $0.23 | $3.03 | $7.26 |
| 3 | 12 + 6 | $1.48 | $10.67 | $16.14 |
| 4 | 12 + 6 | $5.90 | $10.67 | $20.57 |
| 5 | 12 + 6 | $10.33 | $10.67 | $25.00 |

A $25 limit leaves nothing spare in the last round. If tasks cost 30% more than expected, it reaches $28.10. **$30 covers that**, and up to about 48% more, so we suggest $30.

**Stop conditions for 240 foci**
- Task 0 alone. Stop if any check fails, it takes over 2.5 hours, or two or more of its four foci have no usable window.
- Then tasks 1 to 5. After these 24 foci, stop if more than 20% have no usable window or the projected total passes the approved limit.
- Then rounds of 18 tasks, with the same cost and yield check after each. A round is refused if its worst case would break the limit.
- 3.5-hour limit per task, no automatic retries, one rerun with the same seeds for an infrastructure failure. Stop if more than three tasks fail.
- **Start by 28 December.** No launches after 30 December, and everything downloaded and hash-checked by 1 January. If generation stops early, use every finished focus and report the smaller count. The decision to stop never uses model scores.

**Can the raw output be deleted after hash-checked extraction?** Yes for the planned analysis, which needs only the clips, the original focal traces and the manifests. Those are in the archive we download. Two things are lost:
- **Different windows.** Rejected or badly placed spikes can only be cut again from raw data. In M1 and M2, 100 of 315 windows were dropped because the spike sat near the edge.
- **An exact copy.** The same seeds gave identical raw data twice on this laptop, but a cloud run has never been compared with a rerun elsewhere.

Deleting saves little, since 96 GB costs about $1.90 a month. Downloading all of it would cost about $11.50. We suggest keeping the raw data until the clips are verified and scored, then letting the user decide before the credits expire on 3 January. The bucket keeps deleted files for seven more days and those are still billed.

## Before launch

1. **Cloud account, checked read-only on 23 December after login.** Billing is enabled, no jobs, VMs, disks or addresses remain, and the bucket holds 15.9 GB. Limits are 12 CPUs overall, 8 E2 CPUs and 250 GB of SSD, which fit three VMs. The remaining credit is not visible from the command line, so the user should check it in the console.
2. ~~Score the 12-foci benchmark and recompute the spread with background.~~ Done 23 December. 80 is enough for an estimate, 240 for a likely verdict. The user decides.
3. The generator and job builder now accept a list of foci, a seed and conditions (`--conditions 0`). `nmm_pilot/m3_foci.py` previews the foci and keeps earlier ones if the count grows. `nmm_pilot/terraform_m3/` submits ranges of tasks and checks foci count, task count and spending limit. It has only been validated and planned. It refuses to submit without a recorded approval. `nmm_pilot/m3_fetch.py` downloads the results and checks every task against the committed plan without reading any model score. Condition 0 alone gave exactly the same raw signal, spike time, clip and seeds as a run with all three conditions (focus 0, one five-second chunk, one clip, `nmm_pilot/compare_conditions.py`).
4. Commit foci, seeds, cases and the scoring version. Done on 25 December 2026, before any M3 scoring: [`m3_cases/`](m3_cases) holds 1,374 single-spike and paired cases from 232 foci, and the hash of each of the 37,152 EEG inputs. Eight foci have no usable window and are left out: 277, 417, 839, 908, 909, 920, 923 and 936.
5. User approves the launch and the spending limit.

## Stop conditions

- **First task alone.** Stop if any check fails, it takes over 2.5 hours, or two or more of its four foci have no usable window.
- Stop launching if projected total cost passes USD 10, or if more than 20% of finished foci have no usable window after 20 foci.
- No automatic retries. A failed task is reported, then rerun once with the same seeds if the cause is infrastructure.
- Per-task time limit 3.5 hours. With a USD 10 limit the last 14 tasks go in two rounds of seven, because one round of 14 could reach USD 11.84 in the worst case.
- **No launches after 30 December.** Results downloaded and hash-checked by 1 January. Credits expire 3 January 2027.
- No scoring until all foci are in and verified. No adding foci after seeing model differences.
