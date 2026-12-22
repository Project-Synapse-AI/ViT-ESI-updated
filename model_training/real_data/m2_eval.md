# Fresh NMM frozen evaluation

Run from the worktree root using the CUDA-enabled fork environment. Supply one or more verified `results.tar.gz` files with their sibling `results.sha256` and `exit-code.txt`. The reference fork holds the archived replay, anatomy, published-montage manifest inputs, and A4 checkpoint exports. The DeepSIF checkout holds the published model and distance matrix.

```powershell
& D:/dev/fyp/ViT-ESI-updated-fork/venv/Scripts/python.exe -m model_training.real_data.m2_eval --reference-root D:/dev/fyp/ViT-ESI-updated-fork --deepsif-root D:/dev/fyp/DeepSIF --out <new-output-directory> <verified-archive-1> <verified-archive-2>
```

The evaluator verifies clip and archive digests and excludes duplicate windows and duplicate clip content. It draws 12 windows in round-robin focus order across at least six distinct foci. Within each focus it orders by generation seed, condition and window start. It forms six two-focus pairs with no clip reused across pairs and requires strictly positive separation between their patches. Pairing prefers longer minimum interpatch distance and backtracks if a preferred edge would prevent a complete pairing. Singles and pairs share clips, so the two groups are statistically dependent.

Each focus gets the 10-region patch and positive-peak scale from the first archived test metadata row for that center. Fresh generation supplies the center waveform, while the archived foreground projector preserves its original distance decay and lead-field projection. Applying the archived scale keeps the same projection convention, but the two focus amplitudes in a pair can differ and influence which focus is more visible at the observed EEG peak. The selected row, scale, regions, clip hash and source window are recorded.

The four SNR conditions add white Gaussian sensor noise to foreground-only projected EEG at 5, 10, 15 and 20 dB. Each case reuses its noise realization across SNRs. All four frozen methods score the same max-absolute-normalized EEG at its observed sensor-standard-deviation peak. The archived scorer computes average precision, Otsu precision and recall, active-region count and symmetric localization error, alongside the other archived map metrics. The control applies one seeded permutation of atlas regions to the true masks and scores the same predictions. This preserves foreground prevalence and overlap relations between masks.

Successful M2 output has 18 cases, 72 unique EEG inputs and 576 rows including the shuffled-label control. The output contains per-case scores, grouped summaries and a provenance manifest. `--m1-smoke` explicitly scores one real single from the verified M1 archive, with four unique EEG inputs and 32 rows. It exercises the full CUDA scoring path for singles.
