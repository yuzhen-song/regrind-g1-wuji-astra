# REGRIND local WujiHand workspace

For a fresh clone, start with [REPRODUCING.md](REPRODUCING.md). The install/retry
command below assumes that local Python and pinned vendor checkouts already
exist. Exact observed package versions are in `configs/environment-freeze.txt`.

All project downloads, Python environments, install caches, logs and temporary
files belong under `/home/yujia/yuzhen/REGRIND`. Do not reuse or modify another
user's installation or stop their GPU jobs.

## Layout

- `.bootstrap/`: installation tool (uv)
- `.runtime/python/`: independent CPython 3.11
- `.venv/`: project packages, including Isaac Sim 5.1.0
- `vendor/IsaacLab/`: Isaac Lab v2.3.0 source
- `.runtime/`: project caches, configuration and temporary files
- `logs/`: installation and simulation logs

## Install or retry

```bash
cd /home/yujia/yuzhen/REGRIND
bash scripts/install_local.sh > logs/install_local.log 2>&1
```

Official installation reference:
https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html

## Visualization and recording (current priority; no RL)

The original Isaac Sim 5.1 RTX renderer crashes with this host's 595-series
driver. Physics works without cameras. The local video path uses MuJoCo EGL
only to render original mesh geometry and saved poses, without changing the
shared driver or using MuJoCo to compute the task's dynamics.

Record the supplied kinematic reference:

```bash
cd /home/yujia/yuzhen/REGRIND
bash scripts/record_wuji_video.sh reference
```

Output: `outputs/visualization/small_table/wuji_reference.mp4` (1280 × 720, 30 fps).
The hand and object follow the H5 poses; the visible lift is a reference motion,
not evidence of successful contact-based grasping.

Record actual original Isaac physics, then render the saved state sequence:

```bash
bash scripts/record_wuji_video.sh physics
```

This runs one `Regrind-WujiHand-Scissors-Play-v0` environment for 270 steps at
normal gravity, with zero residual actions on the original motion targets. It
does not train a policy. Original task randomization remains in place; there
are no custom object position changes. The user-requested smaller table is used
for both physical collisions and rendering. States are in
`outputs/visualization/small_table/wuji_physics_states.npz`; video is
`outputs/visualization/small_table/wuji_physics.mp4`. Logs are in
`logs/wuji_physics_capture.log`. The Isaac license acceptance previously used
for this workspace is passed by the wrapper.

Re-render existing physics states without restarting Isaac:

```bash
bash scripts/record_wuji_video.sh render-physics
```

Open `outputs/visualization/index.html` to choose the original or small table,
then use each folder's playback page or open its MP4 files directly. New
recordings go into `small_table/`. Render options include `--width`, `--height`,
`--fps`, `--azimuth`, `--elevation`, and `--distance`. Camera options only affect
the view, not object positions or recorded physics. Each recording also creates
a PNG preview, JPG contact sheet, and JSON metadata. The physics renderer checks
MJCF link positions against saved Isaac link positions before producing video.

If only visualization dependencies need installing:

```bash
source scripts/local_env.sh
.venv/bin/python -m pip install -r configs/visualization-requirements.txt
```

`run_local.sh` selects the workspace's Python and configures Kit portable mode.
`local_env.sh` keeps datasets, caches, configuration, and temporary files local.
Reinforcement learning is paused by the user's current instruction. Supported
G1 + Wuji integration and the first two GPT experiment rounds have since been
implemented; physical scissors grasping has not succeeded. See README.md and
ASTRA_MOTION.md for current round-3 preparation and model settings.

## Smaller table for later humanoid integration

`source/regrind/regrind/assets/scenes/wuji_scissors.json` is the shared Wuji
scissors scene configuration. The user requested reducing the table:

- Width/depth: 0.70 × 0.70 m → 0.35 × 0.35 m (75% less footprint area).
- Thickness: restored to the original 0.40 m after the user clarified that
  the intended change is a visibly smaller footprint.
- Surface height: unchanged at 0.952 m; center z remains 0.752 m.
- Table center x/y is (0.16, -0.16) m beneath the existing scissors position.
  Hand/object reference coordinates are unchanged.

The near-table scissors geometry spans about 21 × 20 cm in the previous actual
physics recording. Centering the 35 × 35 cm table beneath the object covers this
range without shifting the object trajectory. Later humanoid placement can be
assessed once its body and arm are present in the scene.

The small-table setting applies to Wuji scissors only. Other tasks retain their
upstream table dimensions. Physics NPZ captures now contain table size and
position, so rendering older states preserves the dimensions actually simulated.
Original large-table videos/states were retained in
`outputs/visualization/original_table/`.
Current small-table videos/states are in `outputs/visualization/small_table/`.
The intermediate 55 cm recordings were removed at the user's request.
