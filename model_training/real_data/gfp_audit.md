# What does GFP scaling contribute? (#44)

Written before scoring. Results go below once the run is complete.

## Question

ViTESI is trained with a cosine loss, which ignores amplitude at each time point. The thesis evaluation then applies `gfp_scaling`: at each time point the whole source map is multiplied by one positive number so that its projected scalp spread equals the observed EEG spread. Does that step supply ViTESI's timing, and would it help the other methods equally?

The concern comes from an outside audit of 15 December, which reported one sample whose raw peak was 46–50 ms off and 0–2 ms off after scaling. That is one sample on older checkpoints, so it is treated as a lead.

## What can and cannot change

One positive number per time point cannot change which regions rank highest **within** a frame. Single-frame AP, AUC, energy fraction, Otsu map and peak distance should therefore be identical. The run checks this on every case. Scaling can change anything that compares time points: peak timing, energy outside the active interval, the strongest region over the window and the whole-window Otsu mask.

## Data and methods

- **Data:** all 2,000 cases of frozen SEREEGA `test2k_s1` at 5 dB white noise, noise seed = sample index. No subset.
- **Models, all frozen:** A4 ViTESI 6L (`532cbeee`), A4 ViTESI 3L (`aa050e47`), original DeepSIF (`569c04fd`), sLORETA with fixed lambda² = 0.04.
- **Arms:** raw output and the same output after GFP scaling, from the same EEG. Every method gets both.
- **Input:** noisy EEG divided by its own largest absolute value, for every method. ViTESI is also run with the thesis input scaling, which borrows the minimum and maximum of the *clean* EEG. That arm exists to match the published A4 scores.
- **Control:** the time of the largest observed EEG spread, with no model at all. It shows how much timing the EEG alone provides.

## Measures

| Measure | Definition | Role |
|---|---|---|
| Time error | Thesis rule. The best region near each true seed at the true time, then the distance between its own peak time and the true peak | Primary |
| Seed time error | Peak time of the estimate at the true seed region itself, all sources | Check on the primary |
| Energy outside activity | Share of squared output, all regions, at times when no source is at or above 10% of its own peak. Repeated at 50% | Primary |
| Whole-cortex LE | Distance between the regions with the most energy over the window, truth against estimate | Primary |
| Whole-cortex time error | Peak time difference between those two regions | Secondary |
| Whole-window mask | Corrected DeepSIF Otsu mask from `shared_protocol.py` against the union of patches: precision, recall, F1 | Secondary |

The union is used because 426 of the 2,000 cases have overlapping patches, so regions cannot be assigned to one source.

## Checks before any result counts

1. Scaled ViTESI with thesis input reproduces the published A4 LE and time error per case.
2. Raw output reproduces the archived peak-frame scores of 20 December for all four methods.
3. The batched scaling equals `utils.utl.gfp_scaling`, and the fast time error equals `utl_eval.sample_metrics`, on the first cases of each shard.

**Changed after a 96-case smoke test, before the full run.** Many SEREEGA pulses are centred on an odd millisecond, so the true peak is two equal samples. The first script broke that tie differently from the thesis evaluator, which moved six timing scores by one sample per source. It now uses the thesis rule. Measures and reading rules are unchanged. The checks above are enforced: at least 99% of A4 rows equal, archived scores within 0.001, no change in any single-frame score.

**Changed after the full run.** The "no change in any single-frame score" limit was too strict for 32-bit arithmetic. Three of 12,000 Otsu maps changed by 2 to 4 regions, and one of 8,000 archived counts differed by 1. Multiplying those three frames by 400 plain constants, without GFP, flips them between the same two counts, because a value sits on a histogram bin edge. The limit is now 0.1% of maps, with AP, AUC and energy fraction within 0.00001 and each within-frame map within 0.000001. The scored rows were not changed or rerun.

## How to read it, decided in advance

Differences are paired per case, with 95% bootstrap intervals over 2,000 resamples of cases. Single and multiple sources are also shown apart.

- **Scaling contributes to timing** if raw minus scaled time error is at least 2 ms (one sample) and its interval excludes zero.
- **Scaling supplies most of the timing** if it also removes more than half of the raw time error.
- **It helps everyone equally** if the ViTESI gain minus the DeepSIF gain, and minus the sLORETA gain, both have intervals that include zero or are under 2 ms.
- If raw 6L is no better than the EEG-only control, its raw time course adds no timing information beyond the EEG.

**Limits known now:** SEREEGA pulses are ViTESI's training family and not DeepSIF's, so this cannot rank the two models. White noise only, one noise level, one training seed.

## Results · 23 December 2026

All 2,000 cases, scored at `dbef315`. Scaled ViTESI with thesis input equals the published A4 LE and time error on every case for both depths.

**Short answer.** Scaling makes ViTESI's timing better, but it does not supply most of it over the whole test set. With a single source it supplies nearly all of it, and the result is no better than reading the peak time off the EEG. The same scaling makes DeepSIF and sLORETA timing worse.

### Mean time error, ms (thesis rule)

| | All, raw → scaled | Single (498), raw → scaled | 2–4 sources (1,502), raw → scaled | All, raw minus scaled [95% interval] |
|---|---:|---:|---:|---:|
| ViTESI 6L | 16.4 → 11.9 | 6.8 → 0.5 | 19.6 → 15.7 | +4.5 [2.5, 6.7] |
| ViTESI 3L | 19.2 → 12.2 | 10.7 → 0.5 | 22.0 → 16.1 | +7.0 [4.8, 9.2] |
| Original DeepSIF | 6.5 → 15.5 | 2.8 → 2.8 | 7.7 → 19.7 | −9.0 [−10.8, −7.4] |
| sLORETA | 13.6 → 50.8 | 0.9 → 1.0 | 17.8 → 67.3 | −37.2 [−40.7, −33.7] |
| EEG peak, no model | 22.9 | 0.5 | 30.3 | |

Means are pulled up by a minority of large misses. The medians over all cases are 6 → 1 ms for 6L, 8 → 1 for 3L, 4 → 2.7 for DeepSIF and 2 → 2 for sLORETA.

### Other measures, all cases, raw → scaled

| | Energy outside activity (10% level) | Whole-cortex LE mm | Whole-window mask F1 | Regions in mask |
|---|---:|---:|---:|---:|
| ViTESI 6L | 80.9% → 36.9% | 42.0 → 38.6 | .775 → .699 | 133 → 112 |
| ViTESI 3L | 80.0% → 36.8% | 43.3 → 40.6 | .776 → .705 | 140 → 113 |
| Original DeepSIF | 10.4% → 42.0% | 41.2 → 41.0 | .436 → .421 | 51 → 55 |
| sLORETA | 65.8% → 87.0% | 37.6 → 54.1 | .306 → .281 | 901 → 987 |

The truth has 0.2% of its energy outside activity and 173 labelled regions per case on average (73 single, 206 multiple).

### Whole-cortex LE by source count, mm

| | Single, raw | Single, scaled | 2–4 sources, raw | 2–4 sources, scaled |
|---|---:|---:|---:|---:|
| ViTESI 6L | **5.8** | 12.4 | 53.9 | 47.3 |
| ViTESI 3L | **7.0** | 21.7 | 55.3 | 46.8 |
| Original DeepSIF | 13.7 | 13.6 | 50.3 | 50.1 |
| sLORETA | 14.5 | 31.0 | 45.3 | 61.7 |

**The 42 mm average for raw 6L is driven by the multi-source cases.** This measure compares only the strongest true region with the strongest predicted one, so with several sources it can pair two different sources. With one source, raw 6L is 5.8 mm off. SEREEGA is ViTESI's training family, so this is not a ranking against DeepSIF.

### Against the rules set in advance

- **Scaling contributes to timing: yes** for both depths.
- **Scaling supplies most of the timing: no overall** (28% of the 6L raw error removed, 36% for 3L). For single sources it removes over 90%.
- **It helps everyone equally: no.** The 6L gain exceeds the DeepSIF gain by 13.5 ms [10.9, 16.3] and the sLORETA gain by 41.8 ms [37.7, 45.6].
- **Raw 6L carries timing information beyond the EEG peak: yes with several sources** (10.7 ms better [7.9, 13.4]). With a single source it is worse than the EEG peak by 6.4 ms [4.4, 9.8].

### What this means

- Raw ViTESI produces about as much output when nothing is active as when something is. The cosine loss never penalises that. Scaling removes about half of it by borrowing the EEG's amplitude over time.
- The single example from the 15 December audit was neither reproduced nor contradicted. It used sample 3 of `train8k_s0` with two older BrainForge checkpoints, while this study uses `test2k_s1` with the A4 weights.
- Scaling is part of the ViTESI method as published, so the published timing scores stand. They should be described as model plus GFP scaling.
- Do not scale DeepSIF or sLORETA for a fair table. Give each method its own intended output and state which one it is.
- Single-frame scores cannot depend on this choice. That covers the event, EEG-peak and multi-peak protocols. The whole-window DeepSIF rule does depend on it.
- Scaling is not better on everything. It lowers the whole-window F1 for ViTESI, and for single sources the whole-cortex LE gets worse (6L 5.8 → 12.4 mm).

**Limits.** SEREEGA pulses, white noise at 5 dB, one training seed. SEREEGA is ViTESI's training family, so differences between models are not a ranking. The size of the scaling effect on spikes with background activity was not tested.

## Reproduce

From the PR worktree root, with the fork's CUDA environment. Each range takes about 80 seconds. Run two at a time if memory allows.

```powershell
$py = 'D:/dev/fyp/ViT-ESI-updated-fork/venv/Scripts/python.exe'
$a = '--data-root','D:/dev/fyp/ViT-ESI-updated-fork','--out','model_training/results/gfp-audit-20261223'
foreach ($s in 0,500,1000,1500) { & $py model_training/real_data/gfp_audit.py run @a --deepsif-root D:/dev/fyp/DeepSIF --start $s --stop ($s + 500) }
& $py model_training/real_data/gfp_audit.py summarize @a
```
