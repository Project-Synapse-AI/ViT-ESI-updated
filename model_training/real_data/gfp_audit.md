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

## How to read it, decided in advance

Differences are paired per case, with 95% bootstrap intervals over 2,000 resamples of cases. Single and multiple sources are also shown apart.

- **Scaling contributes to timing** if raw minus scaled time error is at least 2 ms (one sample) and its interval excludes zero.
- **Scaling supplies most of the timing** if it also removes more than half of the raw time error.
- **It helps everyone equally** if the ViTESI gain minus the DeepSIF gain, and minus the sLORETA gain, both have intervals that include zero or are under 2 ms.
- If raw 6L is no better than the EEG-only control, its raw time course adds no timing information beyond the EEG.

**Limits known now:** SEREEGA pulses are ViTESI's training family and not DeepSIF's, so this cannot rank the two models. White noise only, one noise level, one training seed.
