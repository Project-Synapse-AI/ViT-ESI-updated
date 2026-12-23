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
```
