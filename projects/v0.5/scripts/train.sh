#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
project_dir="${repo_root}/projects/v0.5"
export PYTHONPATH="${repo_root}${PYTHONPATH:+:${PYTHONPATH}}"

cd -- "${project_dir}"
exec "${PYTHON:-python3}" train.py \
    --config configs/config_holobrain_common.py "$@"
