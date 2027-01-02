terraform {
  required_version = ">= 1.5"
}

# One apply submits one contiguous range of tasks of extra round c, d or e (extra_rounds.py) as a Batch job, on up to
# 8 N2 VMs (quota 32 CPUs). Limit and dates are a PROPOSAL until `approval` links to Dasun's yes for them.
# Same checks as ../terraform_extra, which keeps the older limit and dates.
# Nothing is submitted without `approval`. Existing objects and the bucket are never managed here.
variable "bundle" {
  type        = string
  description = "Folder written by prepare_batch_pilot.py --plan"
}
variable "project" {
  type        = string
  description = "Google Cloud project. Kept out of committed files"
}
variable "foci_count" {
  type        = number
  description = "Approved number of foci. Must match the bundle"
}
variable "task_count" {
  type        = number
  description = "Approved number of tasks. Must match the bundle"
}
variable "first_task" { type = number }
variable "last_task" {
  type        = number
  description = "Inclusive"
}
variable "retry" {
  type        = bool
  default     = false
  description = "Rerun one failed task from a new bundle with a new run ID"
}
variable "machine" {
  type    = string
  default = "e2-standard-4"
  validation {
    condition     = contains(["e2-standard-4", "n2-standard-4"], var.machine)
    error_message = "Use e2-standard-4 or n2-standard-4."
  }
}
variable "vms" {
  type    = number
  default = 1
}
variable "hours_until_done" {
  type        = number
  description = "Expected hours until this range ends, with every unfinished task before it. See launch-fast.sh"
}
variable "spending_limit_usd" {
  type        = number
  description = "Limit for all extra rounds (b to e) together"
}
variable "committed_usd" {
  type        = number
  description = "VM cost of all extra rounds so far, plus the worst case of any range still running"
}
variable "reserve_usd" {
  type        = number
  description = "Kept back for storage and download"
}
variable "approval" {
  type        = string
  default     = ""
  description = "Link to the user's approval. Empty allows plan only"
}

locals {
  preview = jsondecode(file("${var.bundle}/preview.json"))
  job     = jsondecode(file("${var.bundle}/job.json"))
  group   = local.job.taskGroups[0]
  bucket  = local.group.taskSpec.volumes[0].gcs.remotePath
  tasks   = var.last_task - var.first_task + 1
  id      = format("%s-t%03d-%03d", local.preview.run_id, var.first_task, var.last_task)
  # VM rates from M2. Disk and address about USD 0.015 per hour, assumed.
  hourly     = { "e2-standard-4" = 0.149, "n2-standard-4" = 0.21 }[var.machine]
  max_hours  = tonumber(trimsuffix(local.group.taskSpec.maxRunDuration, "s")) / 3600
  worst_case = local.tasks * local.max_hours * local.hourly
  spec = merge(local.job, {
    allocationPolicy = merge(local.job.allocationPolicy, {
      instances = [{ policy = merge(local.job.allocationPolicy.instances[0].policy, { machineType = var.machine }) }]
    })
    labels = merge(local.job.labels, { scope = split("-", local.preview.run_id)[1] })
    taskGroups = [{
      taskCount        = local.tasks
      parallelism      = var.vms
      taskCountPerNode = 1
      taskSpec = merge(local.group.taskSpec, {
        maxRetryCount = 0
        environment   = { variables = { TASK_OFFSET = tostring(var.first_task) } }
      })
    }]
  })
}

resource "terraform_data" "range" {
  triggers_replace = [local.id, sha256(jsonencode(local.spec))]
  input            = { id = local.id, machine = var.machine, vms = var.vms, tasks = local.tasks, spec_sha256 = sha256(jsonencode(local.spec)) }
  lifecycle {
    precondition {
      condition     = can(regex("^nmm-train-(20261230-c|20270102-[de])$", local.preview.run_id)) && filesha256("${var.bundle}/inputs.zip") == local.preview.archive_sha256 && sha256(local.group.taskSpec.runnables[0].script.text) == local.preview.script_sha256
      error_message = "Bundle is not a verified bundle of round c, d or e."
    }
    precondition {
      condition     = var.foci_count == 242 && var.foci_count == local.preview.pilot_regions && var.task_count == local.preview.tasks && jsonencode(local.preview.conditions) == "[0]"
      error_message = "Foci, tasks or condition differ from the approved plan."
    }
    precondition {
      condition     = var.first_task >= 0 && var.first_task <= var.last_task && var.last_task < var.task_count && floor(var.first_task) == var.first_task && floor(var.last_task) == var.last_task
      error_message = "Task range is outside the plan."
    }
    precondition {
      condition     = (var.first_task > 0 && !var.retry) || (var.first_task == var.last_task && var.vms == 1)
      error_message = "Task 0 and any retry must run alone."
    }
    precondition {
      condition     = contains([1, 2, 3, 4, 5, 6, 7, 8], var.vms) && var.machine == "n2-standard-4"
      error_message = "At most eight N2 VMs, for 32 CPUs in total."
    }
    precondition {
      condition     = var.spending_limit_usd <= 100 && var.reserve_usd >= 5 && var.committed_usd >= 0 && var.reserve_usd > 0 && var.committed_usd + local.worst_case + var.reserve_usd <= var.spending_limit_usd
      error_message = "Even if every task hits its time limit, the range must fit the spending limit. Submit fewer tasks."
    }
  }
  provisioner "local-exec" {
    interpreter = ["PowerShell.exe", "-NoProfile", "-NonInteractive", "-Command"]
    environment = { BUNDLE = abspath(var.bundle), SPEC = jsonencode(local.spec), ID = local.id, RUN = local.preview.run_id, BUCKET = local.bucket, PROJECT = var.project, HOURS = tostring(var.hours_until_done), UPLOAD = var.first_task == 0 || var.retry ? "yes" : "no", APPROVAL = var.approval }
    command     = <<-PS
      $ErrorActionPreference='Stop'
      if ($env:APPROVAL -notmatch '^https://github\.com/') { throw 'Not approved. Set approval to the link of the recorded user approval.' }
      if ([double]$env:HOURS -lt 1) { throw 'Give the real hours until the range ends.' }
      if ((Get-Date).AddHours([double]$env:HOURS) -gt [datetime]'2027-01-03T21:00') { throw 'This range would probably still run after 21:00 on 3 January. Submit fewer tasks.' }
      $file=Join-Path $env:BUNDLE ($env:ID + '.json')
      [IO.File]::WriteAllText($file,$env:SPEC,(New-Object Text.UTF8Encoding($false)))
      if ($env:UPLOAD -eq 'yes') {
        gcloud.cmd storage cp (Join-Path $env:BUNDLE 'inputs.zip') "gs://$env:BUCKET/$env:RUN/inputs.zip" --if-generation-match=0 --project=$env:PROJECT --quiet
        if ($LASTEXITCODE) { throw 'Upload failed or prefix already used. Check before retrying.' }
      }
      gcloud.cmd batch jobs submit $env:ID --config=$file --location=us-central1 --project=$env:PROJECT --quiet --format="value(name)"
      exit $LASTEXITCODE
    PS
  }
}

output "range" {
  value = {
    job              = local.id
    foci             = var.foci_count
    tasks            = local.tasks
    vms              = var.vms
    worst_case_usd   = local.worst_case
    left_after_usd   = var.spending_limit_usd - var.committed_usd - var.reserve_usd - local.worst_case
    results_prefix   = local.preview.results_prefix
    approval_on_file = var.approval != ""
  }
}
