#!/usr/bin/env bash
set -euo pipefail

output="${1:-openpi_train_bundle.tar.gz}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

required_paths=(
  "pyproject.toml"
  "uv.lock"
  "README.md"
  "LICENSE"
  "src/openpi"
  "packages/openpi-client/pyproject.toml"
  "packages/openpi-client/src"
  "scripts/train.py"
  "scripts/compute_norm_stats.py"
  "scripts/docker/compose.yml"
  "scripts/docker/train.Dockerfile"
  "scripts/docker/serve_policy.Dockerfile"
  "scripts/docker/TRAINING_SERVER.md"
  ".dockerignore"
  "assets/pi05_libero_low_mem_finetune"
)

missing=()
for path in "${required_paths[@]}"; do
  if [[ ! -e "$path" ]]; then
    missing+=("$path")
  fi
done

if (( ${#missing[@]} > 0 )); then
  printf 'Missing required training bundle paths:\n' >&2
  printf '  %s\n' "${missing[@]}" >&2
  exit 1
fi

tar \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --transform='s#^#openpi/#' \
  -czf "$output" \
  "${required_paths[@]}"

printf 'Wrote %s\n' "$output"
