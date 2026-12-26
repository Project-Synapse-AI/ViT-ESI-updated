# M3 submission

[Approved](https://github.com/Project-Synapse-AI/ViT-ESI-updated/pull/43#issuecomment-7997757199) for 240 foci, condition 0 and USD 30 in total. Each apply submits one range of tasks as a Batch job. `apply` refuses to submit without `approval`, and after 30 December. The spending check assumes every task in the range hits its 3.5-hour limit. It controls what is submitted. It is not a billing cap, and it trusts the `committed_usd` you enter.

1. The approved foci are in `../m3_foci.json`, written by `m3_foci.py --count 240`. Do not change them.
2. Build the bundle as in [the pilot guide](../README.md), adding `--plan ../m3_foci.json --max-run-seconds 12600` and a run ID starting `nmm-m3-`.
3. Plan with your own state file per range, read it, then apply that plan.

```powershell
terraform init
$env:TF_VAR_bundle=(Resolve-Path ../../../results/RUN_ID).Path
$env:TF_VAR_project="PROJECT"; $env:TF_VAR_foci_count=240; $env:TF_VAR_task_count=60
$env:TF_VAR_spending_limit_usd=30   # only if approved; $env:TF_VAR_reserve_usd=4
terraform plan '-var=first_task=0' '-var=last_task=0' '-var=committed_usd=0' "-state=t000.tfstate" "-out=t000.plan"
terraform apply "-state=t000.tfstate" t000.plan   # without -state, later plans are refused as stale
```

| Step | Range for 240 foci | VMs | Before moving on |
|---|---|---|---|
| 1 | Task 0 | One E2 | Hashes, runtime, yield |
| 2 | Tasks 1 to 5 | Two E2 (1 to 3) and one N2 (4 to 5) | Yield over 24 foci, cost per task |
| 3 | Rest, 18 tasks at a time | Two E2 and one N2 | Cost and yield after each round |

E2 and N2 ranges running together are two applies. Count the first one's worst case in `committed_usd` for the second. If a task fails, its partial output stays. To rerun it, build a new bundle with a new run ID and the same foci file, then submit only that task with `retry=true`.

After each step, download and verify what has finished, from the repository root. `--tasks` limits the check to those already submitted. It exits with an error on any problem.

```powershell
$m3 = '--plan','model_training/real_data/nmm_pilot/m3_foci.json','--runs','RUN_ID','--dest','model_training/results/m3'
python -m model_training.real_data.nmm_pilot.m3_fetch download @m3 --project PROJECT --bucket BUCKET
python -m model_training.real_data.nmm_pilot.m3_fetch check @m3 --tasks 0-5
```

To stop, use `gcloud batch jobs cancel JOB --location=us-central1`. Destroying Terraform state does not stop a job.
