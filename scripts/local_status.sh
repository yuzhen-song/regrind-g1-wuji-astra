#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/local_env.sh"
cd "$REGRIND_ROOT"
for log in logs/download_sim_cache.log logs/install_local.log logs/wuji_scissors_dynamics.log; do
  if [[ -f "$log" ]]; then
    printf '%s\n' "$log"
    tail -n 6 "$log"
  fi
done
du -sh .venv .runtime/cache .runtime/tmp vendor/wheels
df -h .
"$REGRIND_ROOT/.venv/bin/python" -c 'from importlib.metadata import version,PackageNotFoundError
for name in ("isaacsim", "isaaclab", "regrind", "torch", "rsl-rl-lib"):
 try: print(name, version(name))
 except PackageNotFoundError: print(name, "not installed")'
