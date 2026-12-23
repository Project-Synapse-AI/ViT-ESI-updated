# M2-R follow-up · Patch size and spike timing

Two questions were left open by [M2-R](m2r.md). Both reuse its frozen clips, focal scales, noise seeds, checkpoints and archived scorer. No training, cloud jobs or new simulation. The design below was committed before scoring.

## 1. Did precision rise because patches became connected, or because they became bigger?

M2 used 10 consecutive atlas IDs. M2-R used connected patches of 11 to 32 regions. Two extra masks separate the changes, all under the M2 relative decay rule.

| | 10 regions | M2-R size, matched per focus |
|---|---|---|
| Consecutive IDs | M2-R `control` | `ids_matched` (new) |
| Anatomical | `anatomical10` (new) | M2-R `growth` |

`anatomical10` is a connected subset of the M2-R patch, grown from the focus by taking the nearest touching region. Size effect = right minus left. Shape effect = bottom minus top. A larger target makes precision easier by chance, so shuffled-label scores stay alongside.

## 2. Is two-source recall low because one frame is scored against two spikes at different times?

Uses the M2-R `attenuation` sources. Three ways to score the same estimate:

| Protocol | Time chosen by | Compared with |
|---|---|---|
| `eeg_peak` | Largest spread in the observed EEG | Union of both patches (published M2-R rule) |
| `event_0.5` | **True spike time of each source** | Patches at or above 50% of their own peak at that time |
| `eeg_peaks` | Every observed EEG peak at least half the largest, 50 ms apart | Union of both patches |

`event_0.5` uses the labels to choose the time. It is a diagnostic of what the model recovered, not a deployable score. `event_0.1` checks sensitivity to the activity cutoff. `eeg_peaks` uses EEG only.

Timing arms move the same two spikes to 0, 50, 100 and 200 ms apart plus their native gap. Each spike is cut out from 200 ms before to 124 ms after its peak with 24 ms cosine edges, because the focus 721 clip holds a second spike truncated by the window end. `balanced` arms also scale the weaker source to the same scalp peak amplitude as the stronger one. "Strong" and "weak" refer to scalp amplitude at native scale. The `original` arm leaves the clips untouched and must reproduce M2-R exactly before anything is written.

**How to read it, decided in advance.** Compare each source's own recall with the recall for the same 12 patches alone. If `event_0.5` closes most of the gap, the low pair recall came mainly from scoring. If recall stays low at 0 ms, where one frame is valid, the model or its threshold is missing a source. If only `balanced` recovers it, amplitude dominance is the cause. Six pairs built from 12 reused singles support description only, not equivalence or superiority.

## Results · 23 December 2026

**1. Patch size or connectivity? Both, and they act on different metrics.** 12 single sources, mean over 5/10/15/20 dB.

| Regions in each patch | Shape | 6L AP | 6L precision | 6L recall | 6L LE mm | DeepSIF AP | DeepSIF precision | DeepSIF recall | DeepSIF LE mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | Consecutive IDs (M2) | .516 | 31.8% | 70.6% | 7.65 | .508 | 27.4% | 83.5% | 7.41 |
| 11–32 | Consecutive IDs | .546 | 44.7% | 59.8% | 7.12 | .603 | 44.6% | 76.6% | 5.09 |
| 10 | Connected | .768 | 50.8% | 88.5% | 3.49 | .682 | 31.0% | 95.8% | 5.58 |
| 11–32 | Connected (M2-R growth) | .753 | 67.7% | 70.2% | 3.33 | .811 | 58.0% | 90.3% | 3.10 |

- For 6L, precision rose 35.9 points in total. Connected shape gives 19 to 23 points and larger size gives 13 to 17, depending on which is changed first.
- 6L AP and LE gains come almost entirely from shape (AP +.21 to +.25, LE −3.8 to −4.2 mm). Size changes them by at most .03 and 0.5 mm.
- For DeepSIF, size explains most of the precision gain (17 to 27 points, against 4 to 13 for shape).
- 6L marks about 21 regions whether the truth has 10 or 21. DeepSIF marks about 33 and 32. **The AP order of the two models flips with patch size** (6L minus DeepSIF +.086 [−.005, +.177] at 10 regions, −.059 [−.153, +.042] at 11–32). Neither interval excludes zero.

**2. Is low two-source recall a scoring problem? For staggered spikes, yes.** Six pairs, untouched clips, 84 to 636 ms apart.

| Recall | ViTESI 6L | ViTESI 3L | DeepSIF | sLORETA |
|---|---:|---:|---:|---:|
| One EEG-peak frame against both patches (published M2-R) | 35.4% | 35.5% | 42.6% | 35.3% |
| of which the source that is weaker at the scalp | **0%** | **0%** | **0%** | **0%** |
| Every observed EEG peak, no labels used | 55.2% | 59.3% | 71.0% | 61.8% |
| Each source at its own true spike time | 69.0% | 76.7% | 89.9% | 79.6% |
| Same patches alone (reference) | 69.7% | 69.8% | 88.3% | 78.8% |

Scored at its own time, each source is recovered about as well as when it is alone. The one-frame rule could never find the second spike because it was not firing then. The EEG-only rule still misses some weak spikes, since it only accepts peaks at least half the largest.

**3. Simultaneous spikes are a real weakness for every neural model.** Same pairs moved to 0 ms, where one frame is a fair test. Reference is each model's own recall at the native gap in the same amplitude arm.

| Own-patch recall | ViTESI 6L | ViTESI 3L | DeepSIF | sLORETA |
|---|---:|---:|---:|---:|
| Native amplitudes, native gap | 69.5% | 78.0% | 90.2% | 80.3% |
| Native amplitudes, 0 ms | 53.2% | 64.6% | 56.0% | 69.1% |
| Equal scalp amplitude, native gap | 70.7% | 77.9% | 89.8% | 80.4% |
| Equal scalp amplitude, 0 ms | 61.2% | 67.1% | 38.6% | 74.1% |

- At equal amplitude DeepSIF usually keeps one source and drops the other. ViTESI keeps more of both by marking a much larger area (6L 71 regions, DeepSIF 32), with lower precision (43.3% against 55.5%).
- 6L minus DeepSIF at equal amplitude and 0 ms is +22.6 points recall [−2.1, +47.6] and −9.5 mm LE [−16.7, −2.7]. With six pairs this is a lead to test, not a result to claim.
- From 50 ms apart onward, each source is recovered close to its native-gap level.

**Limits.** 12 waveforms, six pairs that reuse them, white sensor noise, no background activity. Intervals resample cases and are descriptive. Part 1 uses the M2 relative decay, parts 2 and 3 the DeepSIF Gaussian. "True spike time" uses labels and cannot be applied to patients.

## Reproduce

Windows PowerShell from the PR worktree root, using the fork's CUDA environment. Use new output paths.

```powershell
$py = 'D:/dev/fyp/ViT-ESI-updated-fork/venv/Scripts/python.exe'
$m2 = 'model_training/results/m2-frozen-20261223'
$m2r = 'model_training/results/m2r-20261223'
$out = 'model_training/results/m2r-followup-20261223'
$ref = '--reference-root','D:/dev/fyp/ViT-ESI-updated-fork','--deepsif-root','D:/dev/fyp/DeepSIF'
$files = 'nmm-m1-20261222-a','nmm-m2-20261223-a','nmm-m2-20261223-b','nmm-m2-20261223-c' | ForEach-Object { "model_training/results/$_/verified/results.tar.gz" }
& $py model_training/real_data/m2r_size_masks.py "$m2r/geometry.json" "$m2/manifest.json" "$out/masks"
foreach ($mask in 'anatomical10','ids_matched') {
  & $py -m model_training.real_data.m2_eval @ref --out "$out/$mask" --geometry "$out/masks/$mask.json" --baseline "$m2/manifest.json" $files
}
& $py -m model_training.real_data.m2r_timing @ref --m2r $m2r --out "$out/timing"
& $py model_training/real_data/m2r_followup_summary.py $m2r $out
```

Per-case SHA-256 prefixes: timing `df0555ed`, anatomical10 `c2dc7f3f`, ids_matched `226d04cb`. The untouched timing arm matched the M2-R EEG hashes and scores on all 72 inputs and four models.
