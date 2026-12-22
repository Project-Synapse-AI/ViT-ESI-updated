# Independent NMM generation pilot

This job runs the 12-region pilot for issue #42 on one `e2-standard-4` VM in `us-central1`. It generates three TVB conditions per region, with ten five-second chunks per condition. The four generation workers use one numerical-library thread each. Batch has a maximum task duration of eight hours and zero automatic retries.

The pilot starts from the exact TVB package versions used in the local independent generation smoke. A standalone Python 3.14.4 interpreter avoids the Python version mismatch with the default Debian 12 interpreter. Octave and its `signal` package are installed on the VM, then checked alongside the 998-node connectivity, the finite 75 × 994 leadfield, and TVB imports. The runtime records exact software versions and input hashes.

## Preparing the job locally

Run from the repository root on Linux or WSL, supplying the actual connectivity and inherited `process_region.m` locations, a Linux x86-64 uv 0.13.4 binary, an existing GCS bucket, and a unique run ID.

```bash
python model_training/real_data/nmm_pilot/prepare_batch_pilot.py \
    --connectivity /path/to/connectivity_998.zip \
    --extractor-dir /path/to/data-generation/forward \
    --uv-binary /path/to/linux/uv \
    --bucket BUCKET_NAME \
    --run-id UNIQUE_JOB_ID \
    --out model_training/results/UNIQUE_JOB_ID
```

Review `preview.json` and `job.json`. The generator only writes local files. Uploading `inputs.zip` to the destination from `preview.json` and submitting `job.json` are separate actions. Use the intended GCP project explicitly for the submission.

The runtime writes stage progress, an exit code, logs, extracted clips, and manifests to the results prefix shown in `preview.json`. It records intermediate valid extracts even when generation exits unsuccessfully. Raw simulation data is excluded from the results archive to keep storage and transfer costs bounded. The independently generated clips contain 500 time samples and 994 cortical regions. Each has a recorded condition, detected spike time and window start, with the simulation seed in its parent region manifest. Clips from the same region/condition/window share a simulation lineage and must remain together when used for subsequent splits.

## Recoverable outputs

Use a new run ID for each attempt. After each condition the job copies the original
2 kHz chunks to `results/checkpoints/a<region>/condition-<index>/` and checks the
destination SHA-256 values. Only consume prefixes with a parseable `complete.json`
and matching file sizes and hashes. A failed attempt can leave partial files.
The generator does not automatically resume. To repeat extraction, restore the
three verified sets of chunks together under `source/raw_nmm/a<region>/` using their
original filenames in a fresh region directory with the matching anatomy file.

The separate `library/` checkpoint contains the region manifest, extracted
500 × 994 matrices and `unscaled_focus.npy` (one 500-sample trace per manifest
clip in order, before the extractor adjusted focal amplitude). Join files by
basename within the region. Keep the off-focus columns as background. Set
patch extent, spatial decay, projected noise and relative timing at assembly.
Record the transformation recipe with the source IDs. Use independent simulation
lineages for development and test. Never count multiple noise draws as independent spikes.

The 12-region pilot stages about 14.35 GB of raw files plus compact clips and
the final archive. Check storage and download costs before scaling up. Retain
raw checkpoints until successful extraction and independent verification of
the compact library. Deletion requires a separate decision.

## Local preflight

Use Python 3.14.4, the adjacent `requirements-tvb.lock`, and Octave with the `signal` package. The generator supports a dependency and anatomy check that does not simulate new data:

```bash
python model_training/real_data/generate_fresh_nmm.py \
    --connectivity /path/to/connectivity_998.zip \
    --extractor-dir /path/to/data-generation/forward \
    --out model_training/results/UNIQUE_PREFLIGHT_ID \
    --regions 0 --seed 809164921 --chunks 1 --workers 1 --preflight-only
```

The resulting `environment.json` lists the software versions, data dimensions and file hashes.
