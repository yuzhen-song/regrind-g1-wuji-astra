# WujiHand reproduction status

All simulation installations and outputs are inside this workspace.

## Completed

- Independent CPython 3.11 under `.runtime/python`, with packages in `.venv`.
- Isaac Sim 5.1.0, Isaac Lab source tag v2.3.0, REGRIND editable installation.
- PyTorch 2.7.0+cu128 passed a real CUDA matrix computation on the RTX PRO 6000 Blackwell.
- Dependency check passed after applying the build/runtime compatibility constraints in `configs/`.
- Original `Regrind-WujiHand-Scissors-Play-v0` task ran for 270 physics steps with normal gravity.
- No custom object position changes or task reward/controller tuning were applied.
- MuJoCo 3.3.7 EGL offscreen rendering passed on the current driver, without
  altering the system or adding a different physical simulation.
- Original H5 reference video was recorded at 1280 × 720 / 30 fps, and fully
  decoded by FFmpeg with exit code 0.
- Actual Isaac physics states were captured for 270 steps and rendered into
  a 9-second video at the same resolution/frame rate. FFmpeg fully decoded it
  with exit code 0. Maximum checked hand link position error between the original
  MJCF and captured Isaac USD states was 1.434e-7 m.

## Original large-table result: grasp has not succeeded

The dynamics replay uses zero residual actions on top of the original motion targets.
The object is initialized once, then moves through physics; it is not teleported along the reference trajectory.

From the original `outputs/visualization/original_table/wuji_physics_states.npz`
recording, before the user-requested table change:

- Initial actual object root z: 0.9566791654 m.
- Maximum actual object root z: 0.9566880465 m.
- Maximum rise from the first simulated sample: 0.0000088811 m (0.0089 mm).
- Final actual object root z: 0.9566771984 m.
- Time at least 5 cm above the first simulated sample: 0 s.

The supplied reference trajectory contains about 19.6 cm of lift, but the original
open-loop dynamics replay did not reproduce it. No trained policy checkpoint was
included in the cloned repository, and RL training has not been started.
The native task randomizes object scale and other properties; repeated runs can
have slightly different values. This recording saved the native object scale
`[1.02463388, 1.00173593, 0.99705982]` for rendering. No position override was added.

## Rendering limitation

The camera-enabled run exited with code 139 in `librtx.scenedb.plugin.so` during
RTX initialization, before the grasp environment started. The host driver is
595.91.07. The matching Isaac Sim 5.1 / 595-series RTX startup problem is documented
in the official project:

https://github.com/isaac-sim/IsaacLab/issues/6785
https://github.com/isaac-sim/IsaacSim/discussions/648

The headless physics run succeeded. Do not change the shared machine's drivers.

## Current priority: visualization, without reinforcement learning

The user requested visualization and video first. No RL process has been
started. The recording path keeps Isaac Sim 5.1 as the physics engine, captures
actual root/joint/link states without cameras, then renders original project
mesh geometry through MuJoCo EGL. The renderer performs forward kinematics;
it never steps MuJoCo physics. The native RTX initialization issue remains.

Commands:

```bash
bash scripts/record_wuji_video.sh reference
bash scripts/record_wuji_video.sh physics
bash scripts/record_wuji_video.sh render-physics
```

Outputs and a local playback page are in `outputs/visualization/`. Reference
video follows the supplied hand/object poses and visibly lifts the scissors;
it must not be reported as a successful physical grasp. Physics video shows
actual saved Isaac states with the original zero-residual controller.

- `index.html`: local browser playback, pause, slow motion, and fullscreen.
- `wuji_reference.mp4`: 161 frames, 5.367 seconds, original kinematic H5 replay.
- `wuji_physics.mp4`: 270 frames, 9 seconds, actual Isaac physics state replay.
- Adjacent PNG/JPG previews and JSON metadata document each recording.

## Previous 55 cm table revision

The first table revision used 0.55 × 0.55 × 0.10 m, reduced from
0.70 × 0.70 × 0.40 m. The surface remains at z = 0.952 m; x/y center and
object/hand reference coordinates are unchanged. The smaller dimensions affect
both Isaac collision geometry and the offline renderer, configured through
`source/regrind/regrind/assets/scenes/wuji_scissors.json`. Other tasks were not
changed. Original large-table recordings are retained in
`outputs/visualization/original_table/`.

The reference video was regenerated with the smaller table. Physics recordings
now save their actual table size/position for rendering consistency.

Small-table verification completed: 270 actual Isaac physics steps and both
updated MP4s fully decoded with FFmpeg exit code 0. Captured table size is
`[0.55, 0.55, 0.10]` m and surface height is `0.95200001` m. The scissors root
height stayed between `0.95637536` and `0.95663434` m throughout the recording,
so it remained supported by the tabletop. Maximum rise was `0.00024605` m;
physical grasp success is still not achieved. Maximum checked hand link frame
error was `1.8912e-7` m. No reinforcement learning was started.

## Current 35 cm table revision

The user clarified that the tabletop footprint should be noticeably smaller,
rather than thinning the table. The table is now 0.35 × 0.35 × 0.40 m:
half the original length/width and 75% less footprint area, with original
thickness restored. Surface height is unchanged at 0.952 m. Only the table
center moves to x/y = (0.16, -0.16) m beneath the existing scissors; object
and hand reference coordinates are unchanged. The shared scene JSON supplies
both actual Isaac collision geometry and reference rendering.

The previous 55 cm recordings are preserved in
`outputs/visualization/previous_55cm_table/`. The original 70 cm recordings
remain in `outputs/visualization/original_table/`.

Current revision verification completed: both 720p/30 fps videos fully decoded
with FFmpeg exit code 0; physics recorded 270 steps with table size
`[0.35, 0.35, 0.40]` m and center `(0.16, -0.16, 0.752)` m. Scissors root z
stayed between `0.95623249` and `0.95631486` m, so it did not fall off the table.
Maximum rise was `0.00006562` m; no physical grasp success or RL training is
claimed. Hand link matching error was at most `1.9764e-7` m.

`table_footprint_comparison.png` compares original/current table footprints with
identical cameras, hand/object poses, and original thickness. Regenerate it with
`source scripts/local_env.sh` and `.venv/bin/python scripts/compare_table_footprints.py`.
