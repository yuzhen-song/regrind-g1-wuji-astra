#!/usr/bin/env bash
# Run the WujiHand scissors task with this workspace's scene settings.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
mode="${1:-dynamics}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  physics)
    exec bash scripts/run_local.sh scripts/replay_retargeted_traj.py \
      --task Regrind-WujiHand-Scissors-Play-v0 \
      --headless --step_dynamics --replay_debug \
      --num_envs 1 --max_steps 270 \
      --object_motion_csv "$project_root/logs/wuji_scissors_physics.csv" "$@"
    ;;
  dynamics)
    exec bash scripts/run_local.sh scripts/replay_retargeted_traj.py \
      --task Regrind-WujiHand-Scissors-Play-v0 \
      --headless --video --step_dynamics --replay_debug \
      --num_envs 1 --video_length 270 \
      --object_motion_csv "$project_root/logs/wuji_scissors_dynamics.csv" "$@"
    ;;
  train)
    exec bash scripts/run_local.sh scripts/rsl_rl/train.py \
      --task Regrind-WujiHand-Scissors-v0 --headless "$@"
    ;;
  play)
    exec bash scripts/run_local.sh scripts/rsl_rl/play.py \
      --task Regrind-WujiHand-Scissors-Play-v0 \
      --headless --video --num_envs 1 --video_length 270 "$@"
    ;;
  *)
    echo "Usage: bash scripts/run_wuji_original.sh {physics|dynamics|train|play} [upstream arguments]" >&2
    exit 2
    ;;
esac
