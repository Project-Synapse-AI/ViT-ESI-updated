# M2-R · Does anatomical source construction change the comparison?

Use the existing verified M2 archives and frozen checkpoints. Follow [M2](m2_eval.md) for prerequisites. Run from the PR worktree root with the published DeepSIF commit available in the local DeepSIF checkout. These commands use Windows PowerShell, WSL Octave 11.1.0, and the local CUDA environment. Use a new output path for an independent replay. Do not overwrite the reference M2.

```powershell
python model_training/real_data/m2r_geometry.py model_training/results/m2-frozen-20261223/manifest.json D:/dev/fyp/DeepSIF model_training/results/m2r-20261223
$files = @('nmm-m1-20261222-a','nmm-m2-20261223-a','nmm-m2-20261223-b','nmm-m2-20261223-c') | ForEach-Object { "model_training/results/$_/verified/results.tar.gz" }
foreach($variant in 'control','growth','attenuation'){
$opts=@()
if ($variant -ne 'control') { $opts=@('--geometry','model_training/results/m2r-20261223/geometry.json','--baseline','model_training/results/m2-frozen-20261223/manifest.json') }
if ($variant -eq 'attenuation') { $opts+='--published-decay' }
& D:/dev/fyp/ViT-ESI-updated-fork/venv/Scripts/python.exe -m model_training.real_data.m2_eval --reference-root D:/dev/fyp/ViT-ESI-updated-fork --deepsif-root D:/dev/fyp/DeepSIF --out "model_training/results/m2r-20261223/$variant" @opts $files
if ($LASTEXITCODE) {throw "failed $variant"}
}
python model_training/real_data/m2r_verify.py model_training/results/m2-frozen-20261223 model_training/results/m2r-20261223
```

## What changes

- **Control** repeats the archived M2 assembly. Verify all per-case results against the frozen CSV.
- **Growth** changes the label masks and corresponding EEG projections. It keeps the relative decay rule. The [published generator](https://github.com/bfinl/DeepSIF/blob/03ccfd7525dcd74248af7787e78c5c21f4fbf143/forward/generate_sythetic_source.m#L25-L88) runs on the 12 selected foci only. Octave builds directional second- and third-layer candidates and smooths their edges. We exclude disconnected, mixed-hemisphere or off-centre candidates. A NumPy permutation chooses the first compatible disjoint combination for each frozen pair. Both RNGs use 20261223. This reproduces the growth algorithm with a pilot-specific draw and selection rule.
- **Attenuation** keeps those masks and uses the published Gaussian with atlas distances in millimetres. The single seeded half-amplitude distance drawn after generation was 48 mm. This changes both distance convention and decay length relative to M2. All runs retain the original centre amplitudes, 75-channel leadfield and foreground-only EEG plus Gaussian sensor noise. This is not a reproduction of the complete DeepSIF training or test dataset.

## Reading the results

The observed EEG peak can move because the EEG projection changes. The same algorithm picks it in all runs. Each peak map is compared with the complete active mask, including the union of both patches for pairs. Asynchronous pairs do not measure full time-resolved recovery. Each pair uses the same two windows as in the control. The pairs reuse singles. Noise directions match across variants, with magnitude adjusted to the specified SNR.

The comparison file contains means over 5, 10, 15 and 20 dB. For each source count, average the four SNR levels within each case before bootstrapping cases. The 95% intervals are descriptive for 12 singles or six pairs. Growth changes both location and number of true regions. AP and precision can change with the positive fraction. Inspect shuffled-mask scores and symmetric distance alongside them.

The renderer `python model_training/real_data/nmm_pilot/patch_audit/m2r_figure.py` uses the actual selected mask from geometry.json. No raw EEG, simulation output or model weights are committed.
