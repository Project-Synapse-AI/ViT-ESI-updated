# Larger NMM benchmark · protocol fixed before scoring

Built from the 315 windows M1 and M2 already produced. No new simulation, training or cloud use. This protocol was committed before scoring (`3be30e8`). Scored on 23 December with the shared module from #44, see the [results](RESULTS.md).

**What it can show.** It still has 12 independent foci, and earlier rounds already looked at all of them. More windows make each focus's average steadier but do not add independent evidence. Treat results as development evidence. The held-out test is M3 ([draft plan](M3_DRAFT.md)).

## Which windows are used

A window is usable when it holds exactly one focal spike, no spike in any other region, and enough room around the peak to cut the spike out (200 ms before, 124 ms after). A spike means a local peak of at least 8, the inherited detector's threshold.

| Windows | Count |
|---|---:|
| Usable | 122 |
| Peak too close to the window edge | 100 |
| More than one focal spike | 66 |
| Spike in another region | 27 |

Up to six usable windows per focus are drawn with a fixed seed. Focus 0 has only two, so there are 68 single cases. `windows.csv` lists every window and why it was dropped.

## Is the off-focus activity usable as background? Yes, as model background

| Check (68 selected windows) | Result |
|---|---|
| Follows the focal spike? Mean absolute correlation within ±100 ms | .356, same as .356 against windows from other foci |
| Same check, touching neighbours only | .361 against .351, difference .010 ± .013 (standard error) |
| Spike-locked rise on the scalp | None. Average peaks below the random-time median (p = .94, 500 draws) |
| Correlation between regions | About 0 |
| Scalp power | 35% in 4–8 Hz, 20% in 8–13 Hz, 5% above 30 Hz |

So labels stay clean: silencing the patch does not leave spike activity elsewhere. **It is not real EEG.** Regions fluctuate independently, so there are no cortical networks, and the rhythm is mostly theta. It is harder than white sensor noise because it passes through the head model, but it does not replace patient data.

## Cases

Every spike is cut out with cosine edges, then given a connected patch from the published DeepSIF growth rule (11 to 37 regions here) and DeepSIF's Gaussian falloff (48 mm half-distance, from M2-R). The 10-region patch is a connected part of the same grown patch. Each replicate draws its own patch.

There are 24 pairs from four rounds. Each focus appears once per round and no pair of foci repeats. Patches never overlap, with 12 to 120 mm between the closest regions.

| Condition | Sources | Patch | Gap | Scalp amplitude | Cases |
|---|---:|---|---:|---|---:|
| `single_grown` | 1 | Grown | | Native | 68 |
| `single_10` | 1 | 10 | | Native | 68 |
| `pair_ref` (reference) | 2 | Grown | 0 ms | Equal | 24 |
| `pair_50ms` | 2 | Grown | 50 ms | Equal | 24 |
| `pair_200ms` | 2 | Grown | 200 ms | Equal | 24 |
| `pair_native` | 2 | Grown | 0 ms | Native | 24 |
| `pair_10` | 2 | 10 | 0 ms | Equal | 24 |

Each pair condition changes one thing from the reference, so effects can be read but interactions between factors cannot.

Every case is built with three backgrounds and sensor noise at 5, 10, 15 and 20 dB, giving 3,072 EEG inputs.

- `none`: spike plus sensor noise.
- `bg15`: spike 15 dB above the background within about ±200 ms of the peak. This is the inherited extractor's own target.
- `bg5`: 5 dB, a stress test.

The spike and the absolute sensor noise are identical across the three arms. Both levels are set from the spike alone, so the quoted dB is the sensor level. Mean total SNR over the whole window is about 12.5, 8 and 0.5 dB. Background comes from the first window's own run, with all labelled regions silenced.

## How results will be read

- **Main contrast:** ViTESI 6L minus original DeepSIF, average precision, `bg15`, mean over the four SNRs, on `single_grown` and `pair_ref`. Everything else is secondary. Scoring time and all metric definitions come from #44.
- **Pairs:** 0 ms pairs use `eeg_peak`. Pairs 50 ms or more apart use `eeg_peaks`, with `event_0.5` beside it. Changed on 23 December 2026, after these 12 foci were scored. [Details](M3_DRAFT.md#pair-rules).
- **Unit:** the focus. Average SNRs, then windows, then foci. Resample foci for intervals. A pair belongs to two foci, so for pairs resample foci and weight each pair by the product of its two counts. Never resample windows.
- Report patch size beside every table and the shuffled-label control beside precision.
- No equivalence or superiority claim from 12 foci.

## Checks passed

- The assembly code reproduces all 48 published M2-R single-spike inputs byte for byte.
- A second build from the archives gave an identical manifest and window table.
- All 3,072 inputs are distinct, finite and 75 × 500. Rebuilt sensor and background levels match their targets.
- Every patch is connected and starts at its focus, pairs are disjoint, and gaps and equal amplitudes are exact.
- The largest scalp spread falls within 50 ms of a true spike in every input.

## Commands

From the worktree root in the fork's CUDA environment. Each takes under a minute with five processes.

```powershell
$py = 'D:/dev/fyp/ViT-ESI-updated-fork/venv/Scripts/python.exe'
$io = '--deepsif-root','D:/dev/fyp/DeepSIF','--m2r','model_training/results/m2r-20261223','--cache','model_training/results/nmm-benchmark-20261224'
& $py -m model_training.real_data.nmm_benchmark verify @io   # rebuilds every EEG and compares with eeg_inputs.csv
& $py -m model_training.real_data.nmm_benchmark build @io --dest NEW_DIR   # needs a new --cache folder
```

For scoring, `Benchmark(deepsif_root, cache)` gives `pairs_of()`, `case(sample_id, condition)` and `eeg(case, background, snr)`. Each source in a case carries its patch, trace, peak sample and strong or weak rank.
