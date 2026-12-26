terraform {
  required_version = ">= 1.5"
}

# Only the Batch submission is tracked. Existing GCS objects and bucket are never resources.
variable "bundle" { type = string }
variable "phase" {
  type = string
  validation {
    condition     = contains(["m1", "m2"], var.phase)
    error_message = "Only bounded pilot jobs are supported."
  }
}
variable "m1_verified" {
  type    = bool
  default = false
}
locals {
  preview = jsondecode(file("${var.bundle}/preview.json"))
  job     = jsondecode(file("${var.bundle}/job.json"))
  id      = local.preview.run_id
  bucket  = local.job.taskGroups[0].taskSpec.volumes[0].gcs.remotePath
  shard   = var.phase == "m1" ? "pilot" : substr(local.id, -1, 1)
  regions = {
    pilot = "0"
    a     = "90 180 270 360"
    b     = "450 541 631 721"
    c     = "811 901 992"
  }[local.shard]
  machine  = local.shard == "c" ? "n2-standard-4" : "e2-standard-4"
  workers  = length(split(" ", local.regions))
  template = local.job.taskGroups[0].taskSpec.runnables[0].script.text
  script   = replace(local.template, "--regions 0 90 180 270 360 450 541 631 721 811 901 992", "--regions ${local.regions}")
  runnable = replace(local.script, "--workers 4", "--workers ${local.workers}")
  spec = merge(local.job, {
    allocationPolicy = merge(local.job.allocationPolicy, {
      instances = [{ policy = merge(local.job.allocationPolicy.instances[0].policy, { machineType = local.machine }) }]
    })
    labels = merge(local.job.labels, { scope = var.phase })
    taskGroups = [{
      taskCount   = 1
      parallelism = 1
      taskSpec = merge(local.job.taskGroups[0].taskSpec, {
        maxRetryCount  = 0
        maxRunDuration = var.phase == "m1" ? "14400s" : "19800s"
        runnables      = [{ script = { text = var.phase == "m1" ? local.runnable : replace(local.runnable, "30s 24200 ", "30s 19000 ") } }]
      })
    }]
  })
}

resource "terraform_data" "pilot" {
  triggers_replace = [local.id, sha256(jsonencode(local.spec))]
  input            = { id = local.id, phase = var.phase, machine = local.machine, regions = local.regions, workers = local.workers, sha256 = sha256(jsonencode(local.spec)) }
  lifecycle {
    precondition {
      condition     = (var.phase == "m1" || (var.m1_verified && can(regex("-[abc]$", local.id)))) && can(regex("^nmm-${var.phase}-[a-z0-9-]+$", local.id)) && can(regex("^[a-z0-9-]+$", local.bucket)) && filesha256("${var.bundle}/inputs.zip") == local.preview.archive_sha256 && strcontains(local.runnable, "--regions ${local.regions} \\") && strcontains(local.runnable, "--workers ${local.workers} --chunks 10") && local.spec.allocationPolicy.instances[0].policy.machineType == local.machine
      error_message = "Verify phase, M1 evidence, archive, pilot template and machine."
    }
  }
  provisioner "local-exec" {
    interpreter = ["PowerShell.exe", "-NoProfile", "-NonInteractive", "-Command"]
    environment = { BUNDLE = abspath(var.bundle), SPEC = jsonencode(local.spec), ID = local.id, BUCKET = local.bucket }
    command     = <<-PS
      $ErrorActionPreference='Stop'
      $file=Join-Path $env:BUNDLE 'bounded.json'
      [IO.File]::WriteAllText($file,$env:SPEC,(New-Object Text.UTF8Encoding($false)))
      gcloud.cmd storage cp (Join-Path $env:BUNDLE 'inputs.zip') "gs://$env:BUCKET/$env:ID/inputs.zip" --if-generation-match=0 --project=fyp-eeg-inverse --quiet
      if ($LASTEXITCODE) { throw 'Upload failed or prefix already used. Check job before retrying.' }
      gcloud.cmd batch jobs submit $env:ID --config=$file --location=us-central1 --project=fyp-eeg-inverse --quiet --format="value(name)"
      exit $LASTEXITCODE
    PS
  }
}
output "results" { value = local.preview.results_prefix }



