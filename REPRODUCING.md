# Rebuilding the archived environment

This guide reconstructs the environment excluded from the GitHub archive.
It was prepared on November 13, 2026 from the existing installation, package
metadata, source repositories and installation scripts. No fresh installation
or new physics trial was performed while writing it. Rebuilding the environment
does not imply that the scissors grasp will succeed: the recorded experiments
failed, and the prepared third round has not been run.

## What is already in the archive

The repository contains source, scene assets, motions, recorded Isaac states,
experiment reports, API decision records, images and videos. You can review the
existing MP4 files without installing the simulation environment. Clone the
private repository using your own GitHub credentials; do not put a token in a
clone URL or in a committed file.

```bash
git clone https://github.com/yuzhen-song/regrind-g1-wuji-astra.git REGRIND
cd REGRIND
```

The commands below assume Bash, with this repository as the working directory.
Do not run installation commands inside another user's environment.

## Observed versions and prerequisites

| Component | Recorded version |
| --- | --- |
| OS / architecture | Linux x86_64 |
| glibc on the original host | 2.39 |
| CPython | 3.11.17 |
| uv used to create the environment | 0.12.24 |
| Isaac Sim distribution | 5.1.0.0 (installation selector: 5.1.0) |
| Isaac Lab | v2.3.0-era source, exact commit below |
| PyTorch / torchvision / torchaudio | 2.7.0+cu128 / 0.22.0+cu128 / 2.7.0+cu128 |
| MuJoCo / PyOpenGL | 3.3.7 / 3.1.10 |
| NumPy / SciPy | 1.26.0 / 1.15.3 |
| setuptools / wheel | 80.10.2 / 0.45.1 |

[environment-freeze.txt](configs/environment-freeze.txt) records 236 installed
package entries, including local editable packages. It is an observed version
snapshot, not a hash-locked wheel archive. The source and platform provenance
are in [environment-provenance.json](configs/environment-provenance.json).

The Isaac Sim pip installation requires glibc 2.35 or newer and Python 3.11.
See the [versioned Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html).
Provide Git, curl and a compatible NVIDIA driver with EGL support before live
rendering. On a managed server, ask its administrator about missing system
libraries or drivers; do not change the shared driver as part of this setup.
Expect large simulator and extension-cache downloads and allow substantial
disk headroom for wheels, installation and temporary download chunks.

## 1. Create workspace-local Python and caches

Run this section only in a fresh clone without an existing `.venv`. The archived
`install_local.sh` assumes Python and vendor sources already exist; it is not
a bootstrap command for an empty clone.

```bash
source scripts/local_env.sh
mkdir -p .bootstrap logs vendor/wheels
curl -LsSf https://astral.sh/uv/0.12.24/install.sh -o .bootstrap/install-uv.sh
# Inspect the downloaded installer before executing it.
UV_INSTALL_DIR="$PWD/.bootstrap" UV_NO_MODIFY_PATH=1 sh .bootstrap/install-uv.sh
.bootstrap/uv python install 3.11.17 --cache-dir "$UV_CACHE_DIR"
.bootstrap/uv venv --python 3.11.17 --seed .venv --cache-dir "$UV_CACHE_DIR"
source scripts/local_env.sh
.venv/bin/python --version
```

The environment script puts managed Python under `.runtime/python`, and package
caches, Kit settings, temporary files and shader caches under `.runtime`.
It does not require editing shell startup files. Installer details are documented
by [uv](https://docs.astral.sh/uv/getting-started/installation/).

## 2. Restore the exact vendor sources

Both repositories were inspected before archiving: no tracked changes or
untracked non-ignored files were present. Isaac Lab's ignored entries were
generated Python caches and package metadata; Unitree had no ignored entries.
There is no identified local source patch to reapply to these two checkouts.

```bash
git clone https://github.com/isaac-sim/IsaacLab.git vendor/IsaacLab
git -C vendor/IsaacLab checkout --detach 3c6e67bb5c7ada942a6d1884ab69338f57596f77

git clone https://github.com/unitreerobotics/unitree_mujoco.git vendor/unitree_mujoco
git -C vendor/unitree_mujoco checkout --detach 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
```

The G1 source assets are expected under
`vendor/unitree_mujoco/unitree_robots/g1/`. Keep the original project licenses.
`vendor/wheels` is a download cache, not a separately modified source repository.
The already archived generated scenes do not substitute for all vendor inputs
needed to build new scenes or run Isaac Lab.

## 3. Install the recorded packages

Run from the repository root so the editable requirements resolve correctly.
These commands download and install packages; they are not part of the offline
checks in the next section.

```bash
source scripts/local_env.sh
export PIP_CONSTRAINT="$PWD/configs/pip-runtime-constraints.txt"
export PIP_BUILD_CONSTRAINT="$PWD/configs/pip-build-constraints.txt"

.venv/bin/python -m pip install --timeout 120 \
  'pip==26.2.1' 'setuptools==80.10.2' 'wheel==0.45.1'

.venv/bin/python -m pip install --timeout 120 \
  -r configs/environment-freeze.txt \
  --extra-index-url https://pypi.nvidia.com \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --find-links vendor/wheels

.venv/bin/python -m pip check
```

The freeze file uses local editable paths for REGRIND and the four Isaac Lab
packages. It does not clone a second copy of this private repository. NVIDIA's
index supplies simulator packages; PyTorch's CUDA 12.8 index supplies the CUDA
builds. The constraints retain the older build dependencies required by this
stack, including `setuptools<81`, `wheel<0.46` and the flatdict build workaround.

If large NVIDIA wheel transfers fail, the existing workspace installer provides
chunked downloads and checked CUDA wheel downloads:

```bash
source scripts/local_env.sh
bash scripts/install_local.sh > logs/reproduce-install.log 2>&1
```

Use it only after sections 1 and 2. It recreates `.runtime/cuda_wheels.txt` and
`vendor/wheels` rather than requiring the original cached paths. It installs a
broader set of dependencies, so rerun the frozen-package installation and
`pip check` afterward to align versions. Package-server availability and a
clean-machine resolver run have not been verified by this documentation update.

## 4. Preserve archive path identity

The original workspace was `/home/yujia/yuzhen/REGRIND`. Some generated XML/USD
resources and historical reports embed absolute paths. In particular, the
cross-trial memory loader requires archived reference paths to resolve inside
the current workspace; changing only the top-level experiment configuration is
not sufficient to migrate all history. Baseline reuse also checks provenance.

For the closest reproduction, use the original absolute path **on a machine
or isolated environment you own**, with the archived relative file layout.
Do not create or alter another person's home directory on a shared host. If
your clone is elsewhere, viewing archived media still works, but simulation
needs a deliberate path migration of generated resources and history. This
guide does not claim that migration has been tested. Do not bulk-replace strings
in original evidence or bypass the path/provenance checks just to make it run.

Keep the historical `small_tabel` spelling: the prepared configuration references
that archived reference directory. New recordings use `small_table`.

## 5. Run offline checks before using the GPU or API

With the reference paths resolved:

```bash
source scripts/local_env.sh
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
.venv/bin/python -B -m unittest discover -s scripts -p 'test_astra*.py'
.venv/bin/python -B scripts/astra_api_probe.py --self-test
.venv/bin/python -B scripts/astra_experiment.py \
  --config configs/astra_closed_loop_round3.json
```

The observed environment passed 71 tests and `pip check`. The preflight should
report `offline_preflight_passed`, with `simulation_started`, `rendering_started`
and `network_used` all false. These are checks on the preserved environment,
not a claim that the above fresh install has been executed. Runtime collision
verification remains pending until a live trial; do not manually mark it true.

The configured output directory must not exist. If you have already run a trial,
make a new experiment configuration with a fresh output directory rather than
deleting or overwriting an earlier trial.

## 6. Configure credentials and explicitly start a new trial

Create `configs/astra_api.local.json` locally with your own credential:

```json
{"api_key": "YOUR_API_KEY"}
```

Never commit this file. GitHub credentials are only needed to access the private
repository; they are not needed by the simulation. Confirm current model access,
API compatibility and pricing for your account. The prepared experiment selects
`gpt-6.1-sol`; the archived successful API calls used `gpt-6-astra`. Review the
model in both the experiment and budget configuration. Historical fee settings
are not a guarantee of present availability or pricing.

Read `AGENTS.md`, obtain shared-server resource authorization, check GPU load,
and review the Isaac software license before live execution. The existing
wrapper passes Isaac's EULA acceptance flag, so invoking it entails acceptance.
The following command is an explicit paid API / simulation / rendering action:

```bash
source scripts/local_env.sh
.venv/bin/python -B scripts/astra_round2_retry.py \
  --config configs/astra_closed_loop_round3.json --gpu 1 --allow-execution
```

Select the physical GPU that is actually available. The wrapper checks it twice,
uses CPU PhysX, disables Isaac RTX cameras, and uses MuJoCo EGL to render recorded
Isaac states. This avoids the observed RTX camera crash on the original host's
595-series driver; it does not establish compatibility with every driver.
The wrapper creates the attempt video after execution if resources allow.
It invokes the project-local simulation launcher; do not replace it with another
user's Isaac installation. No reinforcement learning is required by this trial.

## What can and cannot be reproduced

- Archived evidence: source, recorded states, decisions and videos are preserved.
- Environment recipe: package versions, vendor commits, bootstrap and install
  commands are now recorded; environments and caches can be rebuilt from upstream
  while those artifacts remain available.
- Fresh installation: not yet executed end to end on a clean machine.
- Identical new outcomes: not guaranteed. GPT responses, PhysX contact behavior,
  drivers and hardware can differ; a saved response is evidence, not a new run.
- Successful grasp: not established by either the archive or this guide.

The manifest lists archived payload files and their hashes. It does not include
the manifest itself, credentials, binary Python environments or downloaded wheel
caches. Review this distinction before removing the original installation.
