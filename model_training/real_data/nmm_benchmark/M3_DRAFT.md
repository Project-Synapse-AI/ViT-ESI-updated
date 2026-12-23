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

**This is rough.** With 12 foci the true AP spread could be as high as .37, which would need 212 foci for ±.05. It also assumes roughly normal differences and the same spread once background is added. The benchmark scoring will test that last assumption before launch.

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

1. **User logs in to Google Cloud.** The login has expired, so billing, remaining credits, quota, running VMs, disks and bucket contents are all unchecked today.
2. Score the 12-foci benchmark and recompute the spread with background. Change the focus count if needed, before M3 exists.
3. Small code change: the generator, extractor wrapper and job script are fixed to three conditions and a set list of foci. Test locally that condition 0 alone gives the same clips as before.
4. Commit foci, seeds, cases and the scoring version.
5. User approves the launch and the spending limit.

## Stop conditions

- **First task alone.** Stop if any check fails, it takes over 2.5 hours, or two or more of its four foci have no usable window.
- Stop launching if projected total cost passes USD 10, or if more than 20% of finished foci have no usable window after 20 foci.
- No automatic retries. A failed task is reported, then rerun once with the same seeds if the cause is infrastructure.
- Per-task time limit three hours, so 20 tasks cannot exceed about USD 9.50 of VM time.
- **No launches after 30 December.** Results downloaded and hash-checked by 1 January. Credits expire 3 January 2027.
- No scoring until all foci are in and verified. No adding foci after seeing model differences.
