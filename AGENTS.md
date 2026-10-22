# Workspace boundaries

- The user requires all simulation downloads and installations to stay inside
  `/home/yujia/yuzhen/REGRIND`.
- Other directories belong to other users. Do not inspect, reuse, modify or
  install into their project environments.
- Keep Python, Isaac Sim, Isaac Lab, dependencies, caches, temporary files,
  configuration and generated logs within this workspace.
- Source `scripts/local_env.sh` for installation and use `scripts/run_local.sh`
  for simulation, which supplies project-local Kit portable paths.
- Do not modify the system Python, global packages or shell startup files.
- Invoke Python through this workspace's `.venv/bin/python`, whose base Python
  is in `.runtime/python`. The ambient `python3` belongs to another environment.
- Always source `scripts/local_env.sh` before package manager commands; pass a
  workspace-local cache path explicitly if invoking uv directly.
- Do not stop other users' GPU processes.
- The chosen hand is WujiHand. First reproduce single-hand simulation, then
  integrate Unitree G1. Distinguish trajectory replay from physical grasp success.
- Current priority: visualize and record videos. Do not start reinforcement
  learning unless the user subsequently asks to resume it.
- The user subsequently requested a smaller table for later humanoid integration.
  The user clarified that the footprint must be substantially smaller, rather
  than thinning the table. Wuji scissors uses `assets/scenes/wuji_scissors.json`:
  35 x 35 x 40 cm, surface height 0.952 m, x/y center (0.16, -0.16) m under
  the scissors. Original thickness is restored. Keep object coordinates fixed.
  Other task tables retain their original settings. Save table dimensions/pose
  with physics captures so offline rendering matches the actual scene.
- Isaac Sim 5.1 RTX cameras crash with the shared host's 595-series driver.
  Use `scripts/record_wuji_video.sh`: Isaac computes physics without cameras,
  then the original MJCF/URDF geometry is rendered with MuJoCo EGL. MuJoCo
  rendering does not replace Isaac physics. Do not label reference replay as
  successful physical grasping.
- Keep visualization outputs organized into only two scene folders:
  `outputs/visualization/original_table/` (70 cm original recordings) and
  `outputs/visualization/small_table/` (35 cm current recordings). The root
  `index.html` is the navigation page. New recordings go into `small_table/`.
  The user requested removing intermediate versions; do not recreate them.

## Server Safety Rules

- This is a shared GPU server.
- Never launch GPU-intensive processes without explicit permission.
- Never start Isaac Sim, Isaac Lab, training, or simulation automatically.
- Never kill existing processes.
- Never delete or move files without confirmation.
- Prefer reading files and editing code only.
- Ask for approval before executing resource-intensive commands.
