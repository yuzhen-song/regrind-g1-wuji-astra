#!/usr/bin/env bash
# Actual Isaac physics followed by offline three-view recording; no RL/RTX.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/local_env.sh"
cd "$REGRIND_ROOT"
output="$REGRIND_ROOT/outputs/visualization/small_tabel/g1_wuji_lowered_20cm_left_10cm_orbit_left_30deg_forward_10cm_turn_right_20deg_head_camera_physics"
mkdir -p "$output"
touch "$output/.capture_started"
echo "Capturing G1 + Wuji actual Isaac physics (supported pelvis, no RL)."
OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 \
  bash scripts/run_local.sh scripts/capture_g1_wuji_physics.py --headless --device cpu --output "$output" \
  > "$REGRIND_ROOT/logs/g1_wuji_physics_capture.log" 2>&1
# Kit can close with exit code zero after an error; require the complete state capture.
"$REGRIND_ROOT/.venv/bin/python" - "$output" <<'PY'
import json
from pathlib import Path
import sys
folder = Path(sys.argv[1])
report = json.loads((folder / "physics_capture.json").read_text())
if (report.get("status") != "complete" or report.get("samples") != 641 or report.get("physics_steps") != 2560
        or (folder / "physics_capture.json").stat().st_mtime_ns < (folder / ".capture_started").stat().st_mtime_ns):
    raise RuntimeError("Incomplete capture; inspect logs/g1_wuji_physics_capture.log")
PY
exec "$REGRIND_ROOT/.venv/bin/python" -u scripts/render_g1_wuji_physics.py --folder "$output"
