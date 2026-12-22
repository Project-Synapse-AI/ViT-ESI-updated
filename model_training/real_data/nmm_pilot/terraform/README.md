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

M1 uses one e2-standard-4 with one simulation process and three conditions.
After confirming M1 results and approval, generate three NEW bundles with
unique run IDs nmm-m2-YYYYMMDD-a, -b and -c. Each has a separate GCS prefix
and Terraform state. Never rerun a completed or running job.

|Suffix|Machine|Focal indices|
|---|---|---|
|a|e2-standard-4|90 180 270 360|
|b|e2-standard-4|450 541 631 721|
|c|n2-standard-4|811 901 992|

Run the following in three separate Windows PowerShell sessions, once per
suffix. Replace JOB and set $s to match its last letter. Inspect plans before
applying. The global quota must have 12 free CPUs. The task timeout is
19,800 s, with 19,000 s for the generator, zero retries.

```powershell
$s='a'
$env:TF_VAR_bundle=(Resolve-Path ../../../results/JOB).Path
$env:TF_VAR_phase='m2'
$env:TF_VAR_m1_verified='true'
terraform plan "-state=m2-$s.tfstate" "-out=m2-$s.plan"
terraform apply "-state=m2-$s.tfstate" "m2-$s.plan"
```

Check all three condition manifests and library/complete.json for each
focus, verify archive and clip hashes, then run only the approved comparison.
Report missing or zero-yield foci. Stop for team review before further work.
The upload requires a new object. If interrupted, inspect GCS and Batch before
attempting recovery. The task limits do not cap storage or total charges.
