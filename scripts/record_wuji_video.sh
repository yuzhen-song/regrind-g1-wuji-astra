#!/usr/bin/env bash
# Record Wuji video without RTX cameras or reinforcement learning.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/local_env.sh"
cd "$REGRIND_ROOT"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
output_dir="$REGRIND_ROOT/outputs/visualization/small_table"
mkdir -p "$output_dir"
mode="${1:-reference}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  reference)
    exec "$REGRIND_ROOT/.venv/bin/python" scripts/render_wuji_video.py \
      --output "$output_dir/wuji_reference.mp4" "$@"
    ;;
  physics)
    echo "Recording original Isaac physics states; no cameras or RL."
    OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 \
      bash scripts/run_wuji_original.sh physics \
      --state_npz "$output_dir/wuji_physics_states.npz" \
      > "$REGRIND_ROOT/logs/wuji_physics_capture.log" 2>&1
    ;;
  render-physics)
    ;;
  *)
    echo "Usage: bash scripts/record_wuji_video.sh {reference|physics|render-physics} [render arguments]" >&2
    exit 2
    ;;
esac
exec "$REGRIND_ROOT/.venv/bin/python" scripts/render_wuji_video.py \
  --input "$output_dir/wuji_physics_states.npz" \
  --output "$output_dir/wuji_physics.mp4" "$@"
