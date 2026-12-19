#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec python scripts/soma_finetune.py "$@"
