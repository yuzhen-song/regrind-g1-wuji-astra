#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/local_env.sh"
cd "$REGRIND_ROOT"
exec "$REGRIND_ROOT/.venv/bin/python" -u scripts/g1_wuji_ik.py "$@"
