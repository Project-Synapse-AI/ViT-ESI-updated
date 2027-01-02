#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive

storage=/mnt/disks/nmm-pilot
run_id=@RUN_ID@
@SELECT_TASK@output="$storage/$run_id/results"
work=$(mktemp -d /var/tmp/fyp-nmm-pilot.XXXXXXXX)
mkdir -p "$output"
touch "$work/pilot.log"
exec > >(tee -a "$work/pilot.log") 2>&1

stage() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" | tee "$output/stage.txt"
}

finish() {
    local status=$?
    trap - EXIT
    set +e
    printf '%s final exit code %s\n' "$(date -u +%FT%TZ)" "$status"
    if [ -d "$work/regions" ]; then
        # Keep all extracted clips and their manifests even if generation failed.
        # Raw TVB data is large and remains on the disposable Batch VM.
        tar --exclude='*/source/raw_nmm' --exclude='*/anatomy' \
            -czf "$work/results.tar.gz" -C "$work/regions" . && \
            cp "$work/results.tar.gz" "$output/results.tar.gz" && \
            sha256sum "$work/results.tar.gz" | cut -d' ' -f1 > "$output/results.sha256"
        archive_status=$?
        if [ "$status" -eq 0 ] && [ "$archive_status" -ne 0 ]; then
            status=$archive_status
        fi
        for report in environment summary; do
            if [ -f "$work/regions/$report.json" ]; then
                cp "$work/regions/$report.json" "$output/$report.json"
            fi
        done
    fi
    cp "$work/pilot.log" "$output/pilot.log"
    printf '%s\n' "$status" > "$output/exit-code.txt"
    @CLEANUP@exit "$status"
}
trap finish EXIT

stage 'Installing Octave and system packages'
timeout 300 apt-get -o Acquire::Retries=2 -o APT::Update::Error-Mode=any update -qq
timeout 1200 apt-get -o DPkg::Lock::Timeout=300 -o Acquire::Retries=2 install -y -qq \
    --no-install-recommends octave octave-signal unzip ca-certificates

stage 'Verifying and unpacking pinned inputs'
cp "$storage/$run_id/inputs.zip" "$work/inputs.zip"
printf '%s  %s\n' '@ARCHIVE_SHA256@' "$work/inputs.zip" | sha256sum -c -
unzip -q "$work/inputs.zip" -d "$work"
cd "$work"
sha256sum -c input-sha256.txt
chmod +x "$work/uv"
uv_version=$("$work/uv" --version)
printf '%s\n' "$uv_version"
[[ "$uv_version" == 'uv 0.13.4 '* ]]

stage 'Installing pinned Python 3.14.4 and TVB environment'
export UV_CACHE_DIR="$work/uv-cache"
export UV_PYTHON_INSTALL_DIR="$work/python"
timeout 480 "$work/uv" python install 3.14.4 --no-bin
python_bin="$work/python/cpython-3.14.4-linux-x86_64-gnu/bin/python3.14"
"$python_bin" --version
"$work/uv" venv --python "$python_bin" "$work/venv"
timeout 1200 "$work/uv" pip sync --python "$work/venv/bin/python" --only-binary=:all: "$work/requirements.txt"

stage 'Preflight, TVB simulation and extraction'
timeout --kill-after=30s @GENERATION_SECONDS@ "$work/venv/bin/python" "$work/model_training/real_data/generate_fresh_nmm.py" \
    --connectivity "$work/anatomy/connectivity_998.zip" --extractor-dir "$work/extractor" \
    --out "$work/regions" --regions @REGIONS@ \
    --seed @SEED@ --workers 4 --chunks 10 --conditions @CONDITIONS@ --checkpoint-dir "$output/checkpoints"
stage 'Generation completed, archiving extracted clips'
