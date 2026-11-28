#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
py="${PYTHON:-python3}"
output="${1:-runs/physical-smoke}"
if [ -e "$output" ]; then
  echo "Choose a new output directory" >&2
  exit 1
fi
config=configs/physical_smoke.json
"$py" -m shakewm.cli fixtures --output "$output/raw" --seconds 2
"$py" -m shakewm.cli prepare-physics --config "$config" --manifest "$output/raw/manifest.json" --output "$output/cache" --encoder mock
"$py" -m shakewm.cli train --config "$config" --cache "$output/cache" --output "$output/model" --stop-after 1
"$py" -m shakewm.cli train --config "$config" --cache "$output/cache" --output "$output/model" --resume "$output/model/latest.pt"
"$py" -m shakewm.cli eval --config "$config" --cache "$output/cache" --checkpoint "$output/model/latest.pt" --output "$output/test.json"
