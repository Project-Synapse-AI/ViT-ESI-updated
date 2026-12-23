# M3 draft · held-out NMM test · for review, not approved to run

**Recommendation:** 80 new foci, one simulation run each, condition 0 only. Estimated **about USD 6.50, 11 to 13 hours**. Suggested spending limit USD 10.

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

## What result would count as "close to DeepSIF"? (proposed)

**These margins are proposals.** The user and team decide them before M3 is scored. They were written before the larger 12-foci benchmark was scored, but after seeing M2-R. The benchmark cannot confirm the claim because its foci were already examined.

**Rule for the margins:** a model may give up at most about a fifth of DeepSIF's lead over sLORETA. In M2-R (12 singles, grown patches, foreground only) that lead was .35 in average precision (AP) and 8.1 mm in symmetric distance.

| Measure | Proposed margin | Passes when the 95% interval for ViTESI minus DeepSIF | Reason |
|---|---:|---|---|
| AP | .075 | stays above −.075 | 21% of the lead |
| Symmetric distance | 1.5 mm | stays below +1.5 mm | 19% of the lead, and far below the 11 mm typical spacing of touching regions |

- **Where:** M3 single spikes, grown patches, `bg15`, scored at the largest observed EEG peak (`eeg_peak` in the #44 protocol), mean over the four SNRs, one value per focus. Intervals are two-sided 95% t intervals over foci.
- **Claim:** "close to DeepSIF" needs **both** measures to pass, so no correction for two tests is needed. One pass is reported as one pass, not as closeness.
- **Order:** 6L minus DeepSIF first. 3L minus DeepSIF is the planned second test, and counts as a claim only if 6L passes.
- **Precision and recall always appear together**, with the number of regions marked. M2-R had 6L at +12 points precision and −19 points recall, so either one alone would mislead. They have no margin, and a pass must be described as a similar overall ranking and distance, not the same behaviour.
- **Failed estimates:** if a model marks no regions, distance is undefined. Count these, and use the largest distance any model scored on that input set.
- Pairs, patch size 10 and the other backgrounds are reported with intervals but carry no claim.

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

**The decision this leaves:** 80 foci measures the difference well but will probably not show closeness if 6L is really .043 worse. An 80% chance in that case needs about 235 foci, roughly USD 19 and 30 hours at the rates below. Our recommendation stays at 80, reported as an estimate with its interval whichever way it falls.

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

## Before launch

1. **Cloud account, checked read-only on 23 December after login.** Billing is enabled, no jobs, VMs, disks or addresses remain, and the bucket holds 15.9 GB. Limits are 12 CPUs overall, 8 E2 CPUs and 250 GB of SSD, which fit three VMs. The remaining credit is not visible from the command line, so the user should check it in the console.
2. ~~Score the 12-foci benchmark and recompute the spread with background.~~ Done 23 December, count stays at 80.
3. The generator and job builder now accept a list of foci, a seed and conditions (`--conditions 0`). `nmm_pilot/m3_foci.py` previews the foci and keeps earlier ones if the count grows. The Terraform submission step still accepts only M1 and M2, and needs an M3 phase after approval. Condition 0 alone gave exactly the same raw signal, spike time, clip and seeds as a run with all three conditions (focus 0, one five-second chunk, one clip, `nmm_pilot/compare_conditions.py`).
4. Commit foci, seeds, cases and the scoring version.
5. User approves the launch and the spending limit.

## Stop conditions

- **First task alone.** Stop if any check fails, it takes over 2.5 hours, or two or more of its four foci have no usable window.
- Stop launching if projected total cost passes USD 10, or if more than 20% of finished foci have no usable window after 20 foci.
- No automatic retries. A failed task is reported, then rerun once with the same seeds if the cause is infrastructure.
- Per-task time limit three hours, so 20 tasks cannot exceed about USD 9.50 of VM time.
- **No launches after 30 December.** Results downloaded and hash-checked by 1 January. Credits expire 3 January 2027.
- No scoring until all foci are in and verified. No adding foci after seeing model differences.
