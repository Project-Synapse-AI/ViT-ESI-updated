# Matched DeepSIF on Kaggle

[#23](https://github.com/Project-Synapse-AI/ViT-ESI-updated/issues/23) uses the inherited four-worker FP32 configuration as the incumbent. The benchmark separately records sample-ID, EEG and source-target digests, losses, and validation-output probes. The loader's NumPy noise stream belongs to the worker, so worker-count changes can change EEG values. Turning persistence off can also change the stream across epochs. Only parity-qualified profiles that preserve the incumbent worker count and persistence can be selected.

## Notebook stages

Submit with the benchmark image recorded in the verified A5 notebook metadata and check the actual runtime in the notebook output. From the repository root with the Kaggle environment active:

```powershell
python kaggle/push_job.py --job benchmark --model DEEPSIF --title "matched deepsif issue23 benchmark" --docker-image $image --push
python kaggle/push_job.py --job smoke --model DEEPSIF --title "matched deepsif issue23 recovery" --docker-image $image --push
python kaggle/push_job.py --job timing --model DEEPSIF --title "matched deepsif issue23 full size timing" --docker-image $image --push
python kaggle/push_job.py --job resume-parity --model DEEPSIF --title "matched deepsif issue23 resume parity" --docker-image $image --push
```

The benchmark uses all 8,000 fingerprinted train files, the seed-0 split and batch 8. It screens worker count, pinning, persistence, and prefetch. The generator places the data on the notebook's local scratch storage. The benchmark measures warm throughput, transfer and compute, memory, and loader wait. Benchmark losses and fingerprints are for parity and timing. No patient data is needed in the notebook.

Download the benchmark output and review the proposed profile with `python kaggle/select_deepsif_profile.py <downloaded-out-directory>`. It ranks eligible profiles by projected epoch time using 750 training batches and 250 validation batches. Save the reviewed output to `kaggle/deepsif_training_profile.json` and commit it before submitting smoke. The estimate covers the timed train and validation steps. Before full training, also account for setup, synthetic evaluation, checkpoint writes, packaging, and safety margin.

The smoke requires a committed, parity-qualified DeepSIF profile. It pauses after epoch one, hashes the last checkpoint, resumes to epoch two in the same output directory, and evaluates the two synthetic smoke splits. The smoke verifies epoch, global step, validation, and output recovery. It does not establish identical worker RNG after a process restart. Keep a full scientific run in one session when it fits the measured budget.

The timing notebook runs two uninterrupted epochs on the full 6,000/2,000 split using that same profile. It then scores both full 2,000-sample splits to measure final evaluation overhead. After download, run `python kaggle/check_deepsif_timing.py <downloaded-out-directory>` to verify the traces and project the runtime for all stages. Add Kaggle packaging time and headroom when comparing with the session limit. Its two-epoch weights are timing artifacts.

When the budget exceeds a single session, the resume-parity notebook tests saving the persistent workers' RNG state at the epoch boundary. It runs the legacy two-epoch path, a two-epoch path with RNG capture, and a stop/restart of the captured path after its first epoch. It checks exact worker RNG and batch fingerprints and compares the resulting weights and optimizer states with the legacy run. A passing result is a gate for using the RNG capture option in split training. Checkpoint attachment across Kaggle notebooks also needs verification.

The full notebook uses the frozen 100-epoch protocol and both 2,000-sample evaluations. It saves the best validation checkpoint and the resumable last checkpoint. DeepSIF skips the optional train-loss checkpoint to cut redundant writes. Confirm quota and the measured runtime against the notebook session cap and complete the team's post-smoke handoff before submitting.

When split training is needed and the resume parity check passed, submit the two segments on the same code commit and image:

```powershell
python kaggle/push_job.py --job segment-start --model DEEPSIF --title "matched deepsif issue23 epochs 1 to 50" --docker-image $image --parity-notebook $parity --push
python kaggle/push_job.py --job segment-finish --model DEEPSIF --title "matched deepsif issue23 epochs 51 to 100" --docker-image $image --parity-notebook $parity --handoff-notebook $firstSegment --push
```

Wait for the first notebook to finish with a passing handoff manifest. Its private output is attached to the second notebook. The runner verifies the latest checkpoint and best validation checkpoint by SHA-256 before restoring them. Segment two checks the restored optimizer-step boundary and runs both full evaluations after step 75,000.

Stage logs, progress traces, resource heartbeats, manifests, and checkpoint hashes are saved under `out/`. Use `kaggle kernels logs --follow <owner>/<notebook>` and download the saved outputs after the run.

## Restoring the matched runtime

A later Kaggle continuation requested the same image digest in its local metadata, but the submitting CLI sent only the image-pinning mode. The notebook received PyTorch 2.11.0+cu130 and exited at the matched-profile check before training. The verified resume uses Python 3.13.15, PyTorch 2.11.0+cu128, CUDA 12.8, cuDNN 9.19.0 and one visible Tesla T4.

The [passing recovery notebook](https://www.kaggle.com/code/dasunwijethunga/matched-deepsif-issue23-cu128-parity) creates an isolated Python environment from the first segment's package versions, uses Matplotlib's headless Agg backend, and validates CUDA before regenerating data. Its saved output includes `out/runtime/requirements-cu128.txt`, `out/runtime/setup.log` and the resume-parity manifest. Use the same bootstrap cell and interpreter for the [resumed experiment](https://www.kaggle.com/code/dasunwijethunga/matched-deepsif-issue23-epochs-51-to-100-cu128). Keep source commit `7596e2f` and the original notebook attachments for this continuation.

The restored smoke matched the original worker states, batch fingerprints, weights, optimizer state, and both evaluation results. The parent NumPy state differed between the two fresh environments. The continuation restores that state from the original epoch-50 checkpoint. [Verification and quota record](https://github.com/Project-Synapse-AI/ViT-ESI-updated/issues/23#issuecomment-7300539266)

## Clinical baselines

```powershell
python -m model_training.real_data.run_baselines --method sloreta --deepsif-root $deepsifRoot --out model_training/results/real_data/sloreta
python -m model_training.real_data.run_baselines --method published-deepsif --deepsif-root $deepsifRoot --out model_training/results/real_data/published-deepsif
python -m model_training.real_data.run_baselines --method matched-deepsif --deepsif-root $deepsifRoot --checkpoint $checkpoint --checkpoint-sha256 $weightsHash --out model_training/results/real_data/matched-deepsif
```

The sLORETA operator projects EEG and the lead field to the average-reference subspace, uses identity noise covariance and a uniform fixed-orientation source prior scaled to sensor rank, and applies `lambda2=0.04`. The implementation normalizes by the square root of the resolution diagonal. Its SVD reference and five known-source tests run before patient scoring. [MNE inverse documentation](https://mne.tools/stable/documentation/implementation.html#sloreta)

The published 75-channel secondary reference pins the checkpoint, lead-field atlas ordering and README montage. The 75-channel training entry point at the weight-release revision and the 2022 architecture both specify an ELU after the spatial output layer. The newer generic README example uses the pre-ELU value and names a class absent from the pinned repository. Use the release-era 75-channel configuration and record that discrepancy. Strict weight loading and the shared evaluator check the model dimensions. The window-level electrode order remains the documented #22 assumption. [75-channel weight release](https://github.com/bfinl/DeepSIF/commit/c40fc8425cf301627f048f16ddd178b11d728cec) · [2022 paper](https://doi.org/10.1073/pnas.2201128119)
