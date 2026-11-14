# REGRIND + Unitree G1 + Wuji Hand: GPT Motion Correction

An experimental system for using multimodal GPT supervision to correct an existing dexterous manipulation motion in simulation.

The task is to **insert fingers through the scissors handles, lift the scissors, and perform two open–close cycles in the air**. The starting motion comes from REGRIND. GPT observes what the robot actually did and proposes changes to the next motion segment: wrist position, wrist orientation, finger joint targets, and segment timing.

This project extends [REGRIND](https://github.com/yunhaif/regrind), the implementation of *A Minimalist Retargeting-Guided Reinforcement Learning Recipe for Dexterous Manipulation*. The original documentation is preserved in [README_UPSTREAM.md](README_UPSTREAM.md).

> **Current status:** API integration, synchronized camera observations, bounded motion editing, and physical execution have been exercised. **A successful scissors grasp has not been demonstrated.** The current experiments use a simulated G1 with external pelvis support. Hardware operation and free-standing balance have not been validated.

## Archive snapshot — November 13, 2026

This snapshot preserves the project source, original Git history, latest local
round-3 changes, and recorded experiment artifacts before a requested local
workspace cleanup. Round 3 was prepared and tested offline but was **not run**:
the last authorized launch was deferred because both shared GPUs were busy.
The saved GPU measurements are historical, not current resource telemetry.

The archive includes `outputs/`, `logs/`, and the user-supplied local paper,
in addition to source, assets, configuration templates and documentation.
[ARCHIVE_MANIFEST.json](ARCHIVE_MANIFEST.json) records file sizes and SHA-256
hashes for the payload (the manifest itself is excluded from its own inventory).
Original experiment paths are retained, including historical `small_tabel` paths.

**This is not a full environment backup.** API/GitHub credentials, `.venv/`,
`.runtime/`, `.bootstrap/`, `vendor/`, Python caches, and generated package metadata
remain excluded. Deleting those local directories loses anything not backed up
elsewhere. A clone restores the archived source and experiment records, but not
the simulator installation, vendor dependencies, or authentication.

Start with the [project summary in Chinese](PROJECT_SUMMARY_ZH.md),
[first-round observer report](outputs/visualization/small_table/astra_observer_round1_retry1/round1_summary_zh.md),
[second-round aggregate report](outputs/visualization/small_table/astra_round2_complete/round2_report.json),
and [second-round video player](outputs/visualization/small_table/astra_round2_complete/index.html).
The video player uses adjacent archived media; clone the repository and open the
local HTML file to use it. A private GitHub repository does not automatically
publish this player as a website.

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
| `keep` | Execute a selected reference segment, with chosen timing and a smooth measured-state join |
| `edit` | Apply incremental position, rotation, or finger offsets to the working template, with chosen timing; offsets persist across the template after execution |
| `replace` | Provide complete keyframes and explicitly map them to reference progress |
| `insert` | Execute additional keyframes while holding the reference cursor |
| `request_evidence` | Request more observations from already recorded states |
| `stop` | End the episode without executing another motion segment |

Positions use world-frame metres, angles use radians, and quaternions use **wxyz** order. A keyframe contains wrist position, orientation, and all 20 finger angles. GPT cannot command scissors poses. The original reference file remains unchanged; candidate trajectories and executed states are saved separately.

Only the executed prefix updates physical progress, trajectory version and reference cursor. Executable suffixes are discarded, while committed edits and replacement intervals remain in versioned working templates as unverified plans. Every later segment is generated from measured state and validated again. Speed, range, version, and IK checks run before execution; tiny numerical limit projections are recorded explicitly.

For `keep`/`edit`, `reference_start_s` can select an earlier or later reference segment; null uses the current cursor. `reference_end_s` sets the end of that slice, and `duration_s` controls how long it takes. This allows slower execution, faster execution, and retries of earlier segments while preserving the reference curves. Selecting an earlier reference segment never resets the physical robot, object, or elapsed physics time.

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
- **Earlier memory limitations:** round-2 requests lacked sufficient numerical corrective history. The prepared round-3 code supplies bounded cross-trial measured transitions and recent receipts; it is not an unlimited record of every sample.
- **Geometric uncertainty:** finger-link origins are not calibrated fingertip contact points. Ring-insertion estimates need to be interpreted alongside contact evidence.

Round-3 preparation addresses the supervision issues below. It has not yet established physical grasp success.

## Round 3: Sol, flexible motion timing, and measured memory

[configs/astra_closed_loop_round3.json](configs/astra_closed_loop_round3.json) selects **GPT-6.1 Sol** and explicitly names all three round-2 attempts as memory sources. Round-1 observer analysis is reused as well. Memory contains the previous numeric wrist/finger commands, actual executed endpoints, tracking differences, and physical object outcomes. The current history retains the latest 12 execution receipts.

The model can slow down, speed up, pause, retry a reference segment, edit local targets, or replace keyframes. The whole-reference outline and dense interval speed statistics help it choose timing without erasing finger motion. There is no mandatory reference timetable. Repeated lack of manipulation progress generates an advisory; it does not reject a motion, force acceleration, or require perfect alignment before a bounded grasp attempt.

The [round-3 budget](configs/astra_round3_budget.json) sets `max_calls: null`, so there is **no fixed generation-call count cap**. It retains a **$12 total configured cost ceiling**, with 1,800 seconds of wall time, 60 seconds of physics, a 2,000,000-token total limit, and an 8,192-token per-response output limit. Finite financial and execution limits remain active. These settings prepare a future trial; they do not start it.

Before each generation, the client obtains the model-specific input count through `POST /v1/responses/input_tokens`, including images and the decision schema, then reserves the generation budget. It does not assume that Astra's image-token bound applies to Sol. Counting errors stop that request without sending a generation. The response model identifier is checked against the selected model.

New physical captures also retain drive position targets and available actuator torque estimates, with a read-only driver-configuration snapshot. **Implicit-PD torque estimates are not measured PhysX joint torques.** This instrumentation helps investigate tracking failures; it does not establish their cause or alter the actuator gains.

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
| `scripts/astra_models.py` | Supported model identifiers and reasoning settings |
| `scripts/astra_memory.py` | Cross-trial numeric memory, reference previews, and advisory progress feedback |
| `scripts/astra_scene.py` | Kinematics bridge and actual-state rendering |
| `scripts/astra_scissors_eval.py` | Physical task evaluation |
| `scripts/astra_attempt_video.py` | Three-view experiment video and event timeline |
| `scripts/g1_wuji_ik.py` | G1 + Wuji mounting and reference IK |
| `scripts/capture_g1_wuji_physics.py` | Isaac physical-state capture |
| `scripts/local_env.sh`, `scripts/run_local.sh` | Workspace-local environment and Isaac launcher |

## Environment and setup

For a fresh machine, follow [REPRODUCING.md](REPRODUCING.md). It includes
workspace-local Python bootstrap, exact vendor commits, the observed 236-package
environment snapshot, installation constraints, archive path requirements,
offline checks and the explicitly authorized live-run command. Both vendor
source checkouts were clean when inspected. A clean-machine rebuild has not
been run; this is a documented reconstruction procedure, not a tested container.

The existing workspace uses Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.0, and MuJoCo 3.3.7. See [LOCAL_SETUP.md](LOCAL_SETUP.md), [dependency constraints](configs/pip-runtime-constraints.txt), and [visualization requirements](configs/visualization-requirements.txt) for the local setup. Earlier development notes may describe milestones that are superseded by the experiment status above.

**A fresh Git clone is a source checkout, not a complete simulation environment.** The following are intentionally not included in Git:

- `.venv/`, `.runtime/`, `.bootstrap/`, installation caches, and downloaded wheels.
- `vendor/`, including local Isaac Lab and Unitree model checkouts.
- API credentials and other local secret files.

Experiment records and generated assets under `outputs/` and `logs/` are included
as an explicit exception for this archive snapshot, despite their normal ignore
rules. Future generated outputs remain ignored unless deliberately added.

The G1 builder expects Unitree resources under `vendor/unitree_mujoco/unitree_robots/g1/`. The simulation installation expects `vendor/IsaacLab/`. Obtain those dependencies under the project workspace with their original licenses. `scripts/install_local.sh` is an installation/retry script for a prepared workspace; it assumes the local Python environment and vendor sources already exist.

Use the project Python rather than a shared system environment:

```bash
cd /path/to/REGRIND
source scripts/local_env.sh
```

Before a closed-loop run, prepare a matching reference directory containing `g1_wuji_ik_states.npz`, `g1_wuji_scene.xml`, and its referenced scene assets, plus an actual Isaac baseline capture. Existing experiment configs point to local generated artifacts and must be adjusted on a new checkout. New outputs belong under `outputs/visualization/small_table/`; `small_tabel` appears only in preserved historical paths.

## API configuration

The probe defaults to `gpt-6.1-sol`. Live motion requests use the model selected in the experiment/budget configuration. Both `gpt-6.1-sol` and `gpt-6-astra` are supported; legacy experiment budgets without a model retain Astra. Access depends on the configured account. Model usage and cost estimates use the experiment's configured rates and Standard processing.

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
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B scripts/test_astra_round3.py
```

With matching reference and baseline files available, run the offline preflight:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B scripts/astra_experiment.py   --config configs/astra_experiment.example.json
```

The example budget deliberately contains unset fields. Fill an experiment-specific budget before live use: wall time, physics time, total/output tokens, request timeout, and explicit pricing. A positive `max_calls` sets a generation-count cap; JSON null disables it and requires a total cost cap. Use pre-generation input counting, or explicitly confirm a conservative model-specific image-token bound.

The prepared round-3 offline check reads local prior trials but starts no network or simulation:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B scripts/astra_experiment.py --config configs/astra_closed_loop_round3.json
```

## Running a configured experiment

Review [AGENTS.md](AGENTS.md) and shared-server resource availability first. The live entry requires `verify_collision_geometry_at_runtime: true` in the experiment configuration, an unused output directory, matching local assets, and explicit resource flags. Existing completed-run output directories must not be reused.

After preparing `configs/my_experiment.json` and authorizing resource use:

```bash
.venv/bin/python -B scripts/astra_experiment.py   --config configs/my_experiment.json   --run --allow-simulation --allow-rendering --allow-api
```

The launcher uses CPU PhysX and disables RTX cameras. EGL rendering still uses GPU resources and is guarded by availability checks. This separation addresses the RTX camera/driver incompatibility observed on the current shared host; it is not a guarantee against driver failures.

After funding and explicit shared-GPU authorization, the existing trial wrapper can run round 3 and then produce its full video. For physical GPU 1:

```bash
.venv/bin/python -B scripts/astra_round2_retry.py --config configs/astra_closed_loop_round3.json --gpu 1 --allow-execution
```

Despite its historical filename, the wrapper accepts any explicit experiment configuration. It checks GPU availability twice before starting and checks again before rendering the recorded attempt. It does not schedule a background retry on a busy GPU.

The task evaluator checks distinct finger/ring matches, physical contact, whole-scissors clearance, two actual hinge open–close cycles, and a stable hold. The current configured target is at least 5 cm of clearance and a 2-second hold. Target trajectories and attractive renderings do not establish physical success.

## Videos and experiment records

A completed run retains measured states (`isaac_physics_states.npz`), observation packets, model decisions, candidate trajectories, execution receipts, budget events, and `experiment_report.json`.

To render a recorded run, after authorizing GPU use:

```bash
.venv/bin/python -B scripts/astra_attempt_video.py   --run-dir outputs/visualization/small_table/YOUR_RUN
```

The video combines the overall robot, head camera, and hand close-up views with observation, API wait, decision, execution, and feedback events. API waits may be condensed and are labelled; physical motion is shown separately. Captions use the model's returned explanations and expected effects, not private internal reasoning. Existing captions and model explanations are in Chinese; this README is in English.

Experiment outputs normally remain local. This archive explicitly includes the
existing outputs and logs to preserve the experimental evidence before cleanup;
it still excludes runtime installations and credentials.

## Upstream attribution and license

Based on [yunhaif/regrind](https://github.com/yunhaif/regrind) and the [REGRIND project](https://www.yunhaifeng.com/REGRIND/). The original README and Git history are retained. See [LICENSE](LICENSE) for the MIT license and upstream copyright notice. Robot models, datasets, simulator software, and other third-party resources retain their respective licenses.
## Persistent motion and contact-driven observation

The closed loop now keeps versioned working motion templates. A null
`motion_base_version` selects the latest template; an explicit version selects
an earlier template, including version 0 for the original. Edits are incremental
across the entire template and persist after nonzero execution; template-wide
position and finger bounds are checked before accepting an edit. Use replacement
for interval-local changes. Replacements save their
planned reference interval; inserts remain temporary. Every subsequent segment
starts from measured state and passes the usual IK, speed and joint checks.
Saved unexecuted targets remain plans, not successful physical demonstrations.
Executed rounds save `working_motion_XXXX.npz` and a version ancestry manifest
for review; observations distinguish the original and current template outlines. Physical state never
rewinds when selecting an older template.

Changes in reported hand contact or ring insertion can end a segment early for
fresh observation, including changes in which finger occupies a ring. A
0.25-second cooldown limits repeated pauses and queues changes for the next
eligible control sample. Per-segment
feedback retains transient contact, insertion, peak clearance and tracking error.
This detects reported events rather than guaranteeing detection of every slip.

`grasp_memory.json` retains up to eight improving measured pose landmarks, with
the preceding measured approach pose, segment starting pose and scissors body
and hinge state. Landmarks are bound to the committed motion version. GPT receives these as
keyframe suggestions and must adapt them to the current object pose. Contact
alone does not establish a stable grasp. These changes have CPU regression
coverage; their grasping performance still requires a new physical simulation.
