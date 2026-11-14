"""Offline preflight by default; explicit flags are required to launch resources."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

from astra_loop import ROOT, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/astra_experiment.example.json")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--physics-preflight-only", action="store_true")
    parser.add_argument("--allow-simulation", action="store_true")
    parser.add_argument("--allow-rendering", action="store_true")
    parser.add_argument("--allow-api", action="store_true")
    args = parser.parse_args()
    live = args.run and not args.physics_preflight_only
    config = load_config(args.config, live=live)
    if not args.run:
        from astra_motion import MotionReference
        from astra_baseline import load_baseline
        reference = MotionReference.from_npz(Path(config["reference"]) / "g1_wuji_ik_states.npz")
        baseline = load_baseline(config["reference"], config["baseline_physics"])
        print(json.dumps(dict(status="offline_preflight_passed", simulation_started=False,
            rendering_started=False, network_used=False, credentials_read=False,
            model=config["model"], api_call_limit=config["budget"].get("max_calls"),
            max_cost_usd=config["budget"].get("max_cost_usd"),
            input_token_counting_enabled=config["budget"].get("count_input_tokens_before_send", False),
            prior_trials=len((config.get("loaded_trial_memory") or {}).get("trials", [])),
            prior_executed_segments=sum(t["receipt"].get("executed_steps", 0) > 0
                for trial in (config.get("loaded_trial_memory") or {}).get("trials", [])
                for t in trial["transitions"]),
            reference_duration_s=reference.duration_s, baseline_keyframes=len(baseline["snapshots"]),
            budget_fields_to_configure=config["unconfigured_budget_fields"],
            image_token_bound_confirmed=config["budget"].get("image_token_bound_confirmed", False),
            physical_ring_collision_verified=config.get("collision_geometry_verified", False)), indent=2))
        return
    if not args.allow_simulation:
        parser.error("Resource approval required: --allow-simulation")
    if live and not (args.allow_rendering and args.allow_api):
        parser.error("Closed-loop run also requires --allow-rendering and --allow-api")
    if live and config.get("verify_collision_geometry_at_runtime") is not True:
        parser.error("Live trials require read-only cooked-shape ring verification at startup")
    from astra_resources import require_gpu_headroom
    print(json.dumps(require_gpu_headroom()), flush=True)
    command = ["bash", str(ROOT / "scripts/run_local.sh"), "scripts/capture_g1_wuji_physics.py",
        "--headless", "--device", "cpu", "--reference", config["reference"], "--output", config["output"],
        "--astra_config", str(args.config.resolve())]
    if args.physics_preflight_only:
        command.append("--astra_preflight_only")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    # Preflight never starts renderer/API children; bound this owned startup
    # process as well, in case native initialization fails to return.
    subprocess.run(command, cwd=ROOT, env=env, check=True,
                   timeout=180 if args.physics_preflight_only else config["budget"]["max_wall_seconds"]+60)
    expected = Path(config["output"]) / ("preflight_report.json" if args.physics_preflight_only else "experiment_report.json")
    if not expected.is_file():
        raise RuntimeError("Isaac exited without the required completion report; inspect this run's log")


if __name__ == "__main__":
    main()
