#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python pn.py submit --data data --out output --device "${1:?cpu or gpu}" --mode "${2:-pilot}" --chunk "${CHUNK:-1}"
