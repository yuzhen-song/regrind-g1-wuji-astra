#!/usr/bin/env bash
# Source this file before installing or running this workspace.
export REGRIND_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export REGRIND_DATA_DIR="$REGRIND_ROOT/data"
export TMPDIR="$REGRIND_ROOT/.runtime/tmp"
export XDG_CACHE_HOME="$REGRIND_ROOT/.runtime/cache"
export XDG_CONFIG_HOME="$REGRIND_ROOT/.runtime/config"
export XDG_DATA_HOME="$REGRIND_ROOT/.runtime/data"
export XDG_STATE_HOME="$REGRIND_ROOT/.runtime/state"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export UV_PYTHON_INSTALL_DIR="$REGRIND_ROOT/.runtime/python"
export UV_LINK_MODE=copy
export PYTHONNOUSERSITE=1
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export __GL_SHADER_DISK_CACHE_PATH="$XDG_CACHE_HOME/gl"
export IMAGEIO_USERDIR="$XDG_DATA_HOME/imageio"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export WANDB_DIR="$REGRIND_ROOT/logs/wandb"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb"
export WANDB_CONFIG_DIR="$XDG_CONFIG_HOME/wandb"
export WANDB_MODE=offline
export MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$WANDB_DIR"
if [[ -f "$REGRIND_ROOT/.venv/bin/activate" ]]; then
    source "$REGRIND_ROOT/.venv/bin/activate"
fi
