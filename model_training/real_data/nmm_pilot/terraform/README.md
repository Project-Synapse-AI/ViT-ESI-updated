# Disposable NMM pilot

Windows PowerShell, Terraform >=1.5, gcloud.cmd, Linux bundle builder (WSL).
The built-in terraform_data resource submits one asynchronous Google Batch job
via the CLI. Batch owns VM cleanup. Terraform does not reconcile remote status.
Destroy removes the submission record only. To stop a running task use
`gcloud batch jobs cancel JOB --location=us-central1 --project=fyp-eeg-inverse`.
Confirm the terminal state. Never delete the external bucket or results prefix.

Use ../README.md to prepare a NEW unique bundle (nmm-m1-... or nmm-m2-...).
Use the existing private project bucket. The unmodified job.json and preview
describe the 12-focus template. Never submit them separately. Terraform writes
bounded.json with the actual limits. Run from this directory.

```powershell
$env:TF_VAR_bundle=(Resolve-Path ../../../results/JOB).Path
$env:TF_VAR_phase='m1'
terraform init
terraform validate
terraform plan '-out=pilot.plan'
# Verify one region (0), one worker, no other resource changes.
terraform apply 'pilot.plan'
gcloud batch jobs describe JOB --location=us-central1 --project=fyp-eeg-inverse
```

M1 uses one e2-standard-4 with one simulation process, three conditions, four
hours maximum task duration. M2 uses the other eleven foci with four processes
on one e2-standard-4, eight hours maximum. Both have zero task retries.
After M1 succeeds, verify the three condition complete.json manifests and
library/complete.json, clip yield and hashes on GCS. Compare the duration
with the M2 three-wave runtime before continuing. Only then prepare a new
bundle and use TF_VAR_phase=m2 and TF_VAR_m1_verified=true. Use separate
TF_DATA_DIR and state per concurrent deployment. Check #42 before acting.

A repeated apply with unchanged state does nothing. The upload requires a
new object. If submission is interrupted, inspect GCS and Batch before
attempting recovery. No automatic retry or production mode is provided.
The task duration limits do not cap storage, transfer or total charges.
