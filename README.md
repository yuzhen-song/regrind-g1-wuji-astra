# REGRIND + Unitree G1 + Wuji Hand: Astra Motion Correction

An experimental system for using multimodal GPT supervision to correct an existing dexterous manipulation motion in simulation.

The task is to **insert fingers through the scissors handles, lift the scissors, and perform two open–close cycles in the air**. The starting motion comes from REGRIND. GPT observes what the robot actually did and proposes changes to the next motion segment: wrist position, wrist orientation, finger joint targets, and segment timing.

This project extends [REGRIND](https://github.com/yunhaif/regrind), the implementation of *A Minimalist Retargeting-Guided Reinforcement Learning Recipe for Dexterous Manipulation*. The original documentation is preserved in [README_UPSTREAM.md](README_UPSTREAM.md).

> **Current status:** API integration, synchronized camera observations, bounded motion editing, and physical execution have been exercised. **A successful scissors grasp has not been demonstrated.** The current experiments use a simulated G1 with external pelvis support. Hardware operation and free-standing balance have not been validated.

## Approach

The existing motion supplies the initial manipulation sequence. This experiment does not train a new policy or use a pi0.5 policy. GPT operates as a supervisor of short motion segments; local code performs interpolation, inverse kinematics, validation, and physics execution.

```mermaid
flowchart LR
    A[Existing REGRIND motion] --> B[Motion segment and whole-body IK]
    B --> C[Isaac / PhysX execution]
    C --> D[Measured robot and scissors states]
    D --> E[Head view and fixed hand close-up]
    D --> F[Execution receipts and tracking errors]
    E --> G[GPT observation and motion proposal]
    F --> G
    G --> H[Local motion validation]
    H --> B
```

Physics pauses while observations are rendered and the API request is pending. The next segment starts from the measured robot state. This pause-based loop is a simulation workflow; it is not a real-time hardware controller.

## Components

| Component | Role |
| --- | --- |
| REGRIND motion | Initial wrist trajectory and 20 Wuji finger joint targets |
| Unitree G1 | Simulated 29-joint body and arm supporting the mounted right hand |
| Wuji Hand | Dexterous finger control for handle insertion and grasping |
| Isaac Sim / PhysX | Contact dynamics and actual simulated robot/object motion |
| MuJoCo | CPU kinematics and EGL rendering of recorded Isaac states |
| GPT API client | Multimodal observation, failure hypotheses, and structured motion proposals |
| Local evaluator | Contact, ring insertion, whole-object clearance, and scissors hinge-cycle checks |

The body currently uses external pelvis support. Wrist corrections are mapped to G1 joint targets through whole-body IK, with stance objectives. This does not establish autonomous whole-body balance.

## Observations and editable motion

Each model request includes:

- Synchronized, timestamped images from the head camera and a fixed external hand close-up camera.
- Measured wrist, robot joint, and scissors states, including target-versus-actual tracking errors.
- A short future reference window, the last execution receipt, recent history, and baseline failure analysis.
- Remaining API and execution budgets.

Images are sent as image content. The current implementation samples frames from short intervals; it does not stream a continuous video to the model. An overall robot view is also available in the recorded experiment video.

| Action | Effect |
| --- | --- |
| `keep` | Continue the reference, smoothly joining the measured state |
| `edit` | Apply position, rotation, or finger offsets to a reference segment |
| `replace` | Provide complete keyframes and explicitly map them to reference progress |
| `insert` | Execute additional keyframes while holding the reference cursor |
| `request_evidence` | Request more observations from already recorded states |
| `stop` | End the episode without executing another motion segment |

Positions use world-frame metres, angles use radians, and quaternions use **wxyz** order. A keyframe contains wrist position, orientation, and all 20 finger angles. GPT cannot command scissors poses. The original reference file remains unchanged; candidate trajectories and executed states are saved separately.

Only the executed prefix advances the trajectory version and reference cursor. Unexecuted suffixes are discarded. Edits do not automatically persist into later proposals. Speed, range, version, and IK checks run before execution; tiny numerical limit projections are recorded explicitly.

## Current experiment results

The second experimental round contained three separate attempts:

| Attempt | API calls | Physics time | Outcome |
| --- | ---: | ---: | --- |
| Retry 1 | 5 | 1.0 s | Stopped after a stance-continuity rejection |
| Retry 2 | 4 | 1.0 s | Stopped after a numerical finger-limit rejection |
| Retry 3 | 7 | 10.5 s | Seven segments executed; API call limit reached |

Across the round, 16 API calls were recorded. The final attempt had no rejected proposals, but the scissors did not lift and no snipping cycles were completed.

The main unresolved issues are:

- **Insufficient task progression:** all seven final proposals used `replace`. After 10.5 seconds of physical execution, the reference cursor had reached only about 0.82 seconds of a 5.33-second reference. The cursor is bookkeeping, not proof that the original motion was replayed.
- **Overly conservative alignment:** repeated small corrections did not progress into effective insertion and grasping.
- **Thumb-base tracking:** commanded thumb-base motion was not achieved in several segments; the physical cause remains unresolved.
- **Incomplete corrective memory:** receipts contain decisions and outcomes, but the next request does not receive a complete numerical history of every previous target and measured response.
- **Geometric uncertainty:** finger-link origins are not calibrated fingertip contact points. Ring-insertion estimates need to be interpreted alongside contact evidence.

The next development direction is to preserve the original task sequence more explicitly, apply local corrections, and detect repeated attempts without progress. Increasing the API budget alone does not resolve these issues.

## Repository layout

| Path | Contents |
| --- | --- |
| `source/regrind/` | Upstream task package, hand/object assets, and scene changes |
| `data/` | Tracked demonstrations, retargeted trajectories, and keypoints |
| `configs/` | Camera settings, dependency constraints, example configuration, and experiment settings |
| `scripts/astra_experiment.py` | Offline preflight and explicitly enabled live experiment entry |
| `scripts/astra_loop.py` | Paused-physics observation / decision / execution loop |
| `scripts/astra_motion.py` | Motion editing, validation, and execution transactions |
| `scripts/astra_motion_client.py` | Structured multimodal requests and persistent budget accounting |
| `scripts/astra_scene.py` | Kinematics bridge and actual-state rendering |
| `scripts/astra_scissors_eval.py` | Physical task evaluation |
| `scripts/astra_attempt_video.py` | Three-view experiment video and event timeline |
| `scripts/g1_wuji_ik.py` | G1 + Wuji mounting and reference IK |
| `scripts/capture_g1_wuji_physics.py` | Isaac physical-state capture |
| `scripts/local_env.sh`, `scripts/run_local.sh` | Workspace-local environment and Isaac launcher |

## Environment and setup

The existing workspace uses Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.0, and MuJoCo 3.3.7. See [LOCAL_SETUP.md](LOCAL_SETUP.md), [dependency constraints](configs/pip-runtime-constraints.txt), and [visualization requirements](configs/visualization-requirements.txt) for the local setup. Earlier development notes may describe milestones that are superseded by the experiment status above.

**A fresh Git clone is a source checkout, not a complete simulation environment.** The following are intentionally not included in Git:

- `.venv/`, `.runtime/`, `.bootstrap/`, installation caches, and downloaded wheels.
- `vendor/`, including local Isaac Lab and Unitree model checkouts.
- Generated scene files, physical captures, images, videos, and experiment logs under `outputs/`.
- API credentials and other local secret files.

The G1 builder expects Unitree resources under `vendor/unitree_mujoco/unitree_robots/g1/`. The simulation installation expects `vendor/IsaacLab/`. Obtain those dependencies under the project workspace with their original licenses. `scripts/install_local.sh` is an installation/retry script for a prepared workspace; it assumes the local Python environment and vendor sources already exist.

Use the project Python rather than a shared system environment:

```bash
cd /path/to/REGRIND
source scripts/local_env.sh
```

Before a closed-loop run, prepare a matching reference directory containing `g1_wuji_ik_states.npz`, `g1_wuji_scene.xml`, and its referenced scene assets, plus an actual Isaac baseline capture. Existing experiment configs point to local generated artifacts and must be adjusted on a new checkout. New outputs belong under `outputs/visualization/small_table/`; `small_tabel` appears only in preserved historical paths.

## API configuration

The client currently selects the model identifier `gpt-6-astra` and the Responses endpoint in `scripts/astra_api_probe.py`. Access depends on the configured account. Model usage and cost estimates are recorded using the experiment's configured rates.

Create `configs/astra_api.local.json` locally using the example configuration:

```json
{
  "api_key": "YOUR_API_KEY"
}
```

Alternatively, provide `OPENAI_API_KEY` in the process environment; it takes precedence over the local JSON file. Never commit the real key. Local credential files are excluded by `.gitignore`.

Validate request construction without network access or reading credentials:

```bash
.venv/bin/python -B scripts/astra_api_probe.py --self-test
```

An explicit connectivity request uses `--send` and may incur API charges:

```bash
.venv/bin/python -B scripts/astra_api_probe.py --send
```

## Offline checks

These checks do not start Isaac, rendering, or paid API requests:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B scripts/test_astra_motion.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B scripts/test_astra_experiment.py
```

With matching reference and baseline files available, run the offline preflight:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B scripts/astra_experiment.py   --config configs/astra_experiment.example.json
```

The example budget deliberately contains unset fields. Fill an experiment-specific budget before live use: API calls, wall time, physics time, total/output tokens, request timeout, and a verified image-token bound. A monetary cap also requires explicit pricing.

## Running a configured experiment

Review [AGENTS.md](AGENTS.md) and shared-server resource availability first. The live entry requires `verify_collision_geometry_at_runtime: true` in the experiment configuration, an unused output directory, matching local assets, and explicit resource flags. Existing completed-run output directories must not be reused.

After preparing `configs/my_experiment.json` and authorizing resource use:

```bash
.venv/bin/python -B scripts/astra_experiment.py   --config configs/my_experiment.json   --run --allow-simulation --allow-rendering --allow-api
```

The launcher uses CPU PhysX and disables RTX cameras. EGL rendering still uses GPU resources and is guarded by availability checks. This separation addresses the RTX camera/driver incompatibility observed on the current shared host; it is not a guarantee against driver failures.

The task evaluator checks distinct finger/ring matches, physical contact, whole-scissors clearance, two actual hinge open–close cycles, and a stable hold. The current configured target is at least 5 cm of clearance and a 2-second hold. Target trajectories and attractive renderings do not establish physical success.

## Videos and experiment records

A completed run retains measured states (`isaac_physics_states.npz`), observation packets, model decisions, candidate trajectories, execution receipts, budget events, and `experiment_report.json`.

To render a recorded run, after authorizing GPU use:

```bash
.venv/bin/python -B scripts/astra_attempt_video.py   --run-dir outputs/visualization/small_table/YOUR_RUN
```

The video combines the overall robot, head camera, and hand close-up views with observation, API wait, decision, execution, and feedback events. API waits may be condensed and are labelled; physical motion is shown separately. Captions use the model's returned explanations and expected effects, not private internal reasoning. Existing captions and model explanations are in Chinese; this README is in English.

Experiment outputs remain local by default. Share selected videos and result bundles separately when needed, rather than committing the entire runtime workspace.

## Upstream attribution and license

Based on [yunhaif/regrind](https://github.com/yunhaif/regrind) and the [REGRIND project](https://www.yunhaifeng.com/REGRIND/). The original README and Git history are retained. See [LICENSE](LICENSE) for the MIT license and upstream copyright notice. Robot models, datasets, simulator software, and other third-party resources retain their respective licenses.
