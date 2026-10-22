#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/local_env.sh"
cd "$REGRIND_ROOT"
if [[ ! -x "$REGRIND_ROOT/.venv/bin/python" ]]; then
    echo "Missing local Python environment: $REGRIND_ROOT/.venv" >&2
    exit 1
fi
script="${1:?Usage: bash scripts/run_local.sh scripts/<script>.py [arguments]}"
shift
mkdir -p "$XDG_CONFIG_HOME/kit-settings" "$XDG_CACHE_HOME/kit" "$REGRIND_ROOT/logs/kit"
exec "$REGRIND_ROOT/.venv/bin/python" "$script" "$@" \
    --kit_args "--portable --portable-root=$REGRIND_ROOT/.runtime/kit --/app/userConfigPath=$XDG_CONFIG_HOME/kit-settings/user.config.json --/app/cachePath=$XDG_CACHE_HOME/kit --/app/logPath=$REGRIND_ROOT/logs/kit --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"
