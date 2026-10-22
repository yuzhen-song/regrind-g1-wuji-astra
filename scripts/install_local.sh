#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/local_env.sh"
cd "$REGRIND_ROOT"
export UV_HTTP_TIMEOUT=300
export UV_CONCURRENT_DOWNLOADS=4
export PIP_BUILD_CONSTRAINT="$REGRIND_ROOT/configs/pip-build-constraints.txt"
export PIP_CONSTRAINT="$REGRIND_ROOT/configs/pip-runtime-constraints.txt"
if [[ ! -f "$REGRIND_ROOT/.runtime/cuda_wheels.txt" ]]; then
    "$REGRIND_ROOT/.venv/bin/python" -c 'import pathlib,urllib.request
url="https://download.pytorch.org/whl/cu128/torch-2.7.0%2Bcu128-cp311-cp311-manylinux_2_28_x86_64.whl.metadata"
pathlib.Path("logs/torch_cuda128_dependencies.txt").write_bytes(urllib.request.urlopen(url,timeout=60).read())'
    "$REGRIND_ROOT/.venv/bin/python" scripts/download_cuda_dependencies.py
fi
"$REGRIND_ROOT/.venv/bin/python" -m pip install --no-cache-dir --no-deps \
    -r "$REGRIND_ROOT/.runtime/cuda_wheels.txt"
"$REGRIND_ROOT/.venv/bin/python" scripts/download_sim_cache.py \
    isaacsim-extscache-kit isaacsim-extscache-kit-sdk isaacsim-extscache-physics
"$REGRIND_ROOT/.venv/bin/python" -m pip install --no-deps --no-cache-dir \
    "$REGRIND_ROOT/vendor/wheels/isaacsim_extscache_kit-5.1.0.0-cp311-none-manylinux_2_35_x86_64.whl" \
    "$REGRIND_ROOT/vendor/wheels/isaacsim_extscache_kit_sdk-5.1.0.0-cp311-none-manylinux_2_35_x86_64.whl" \
    "$REGRIND_ROOT/vendor/wheels/isaacsim_extscache_physics-5.1.0.0-cp311-none-manylinux_2_35_x86_64.whl"
"$REGRIND_ROOT/.venv/bin/python" -m pip install --timeout 120 \
    torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
    --index-url https://pypi.org/simple
"$REGRIND_ROOT/.venv/bin/python" -m pip install --no-cache-dir --timeout 120 \
    'isaacsim[all,extscache]==5.1.0' \
    --extra-index-url https://pypi.nvidia.com --find-links "$REGRIND_ROOT/vendor/wheels"
"$REGRIND_ROOT/.venv/bin/python" -m pip install --timeout 120 \
    -e vendor/IsaacLab/source/isaaclab \
    -e vendor/IsaacLab/source/isaaclab_assets \
    -e vendor/IsaacLab/source/isaaclab_tasks \
    -e 'vendor/IsaacLab/source/isaaclab_rl[rsl_rl]' \
    -e source/regrind 'torch==2.7.0' 'torchvision==0.22.0' \
    'setuptools<81' 'wheel<0.46' click==8.1.7 idna==3.10 imageio-ffmpeg \
    -r configs/visualization-requirements.txt
"$REGRIND_ROOT/.venv/bin/python" -m pip check
