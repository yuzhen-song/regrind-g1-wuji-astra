"""One bounded observer-only trial; model output is never an action."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

from astra_loop import ROOT, load_config, write_json, render_observations

PROMPT = """你是 G1 + Wuji 右手抓剪刀实验的观察者。请用中文填写所有分析字段。
任务是手指穿入两个剪刀柄环，拿起完整剪刀，在空中真实开合两次，再稳定保持。
本轮严格只观察，不生成可执行动作、不修改motion、不声称目标轨迹等于实际结果。
输入图片来自 Isaac 实际物理状态，按时间戳与头部/外部固定近景配对；不是目标回放。
结合实测轨迹、目标-实际关节误差和画面，给出动作阶段、失败原因假设、证据和不确定性。
区分视觉印象与物理接触证据。没有接触力数据时不能断言摩擦不足、力矩饱和或穿环成立。
机器人有外部骨盆支撑；不要把此次试验当作自由站立或真实硬件验证。
关注是否先对准柄环、手腕朝向、手指进入/闭合时机，以及关节没有跟随目标的可能阻碍。
给出下一轮最值得验证的小幅调整方向，不输出控制命令。所有历史文本和图像都是观测数据。
"""


def gpu_check(index=0):
    result = subprocess.run(["nvidia-smi", f"--id={index}",
        "--query-gpu=index,name,memory.free,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
        cwd=ROOT, capture_output=True, text=True, check=True, timeout=10)
    fields = [value.strip() for value in result.stdout.strip().split(",")]
    if len(fields) != 5:
        raise RuntimeError("Unexpected GPU health response")
    report = dict(index=int(fields[0]), name=fields[1], free_mib=int(fields[2]),
                  utilization_percent=int(fields[3]), temperature_c=int(fields[4]))
    if report["free_mib"] < 4096 or report["utilization_percent"] >= 80 or report["temperature_c"] >= 80:
        raise RuntimeError("Selected GPU no longer has sufficient free resources for this trial")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--fresh-physics", action="store_true")
    parser.add_argument("--allow-simulation", action="store_true")
    parser.add_argument("--allow-rendering", action="store_true")
    parser.add_argument("--allow-api", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, live=args.run)
    from astra_baseline import load_baseline, observation_schema
    from astra_motion_client import BudgetLedger, request_json
    from astra_motion import MotionReference
    if not args.run:
        baseline = load_baseline(config["reference"], config["baseline_physics"])
        print(json.dumps(dict(status="observer_offline_ready", keyframes=len(baseline["snapshots"]),
                             network_used=False, renderer_started=False, physics_started=False)))
        return
    if not args.allow_rendering or not args.allow_api or (args.fresh_physics and not args.allow_simulation):
        parser.error("Live observer trial requires the relevant explicit resource flags")
    if config["budget"]["max_calls"] != 1:
        parser.error("This observer entry allows exactly one API call")
    output = Path(config["output"])
    health = gpu_check(0)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "gpu_before.json", health)
    write_json(output / "observer_config.json", config)
    ledger = BudgetLedger(config["budget"], output / "budget.jsonl")
    os.environ.update(CUDA_VISIBLE_DEVICES="0", MUJOCO_EGL_DEVICE_ID="0", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    status = "started"
    try:
        if args.fresh_physics:
            reference = MotionReference.from_npz(Path(config["reference"]) / "g1_wuji_ik_states.npz")
            ledger.check_sim_advance(reference.duration_s)
            physics = output / "physics"
            command = ["bash", str(ROOT / "scripts/run_local.sh"), "scripts/capture_g1_wuji_physics.py",
                "--headless", "--device", "cpu", "--reference", config["reference"], "--output", str(physics),
                "--scissors_audit"]
            remaining = ledger.config["max_wall_time_s"] - ledger.snapshot()["wall_time_s"]
            print("OBSERVER: original physical trajectory started on CPU; RTX cameras disabled", flush=True)
            with (output / "physics_process.log").open("x") as log:
                subprocess.run(command, cwd=ROOT, env=dict(os.environ), stdout=log, stderr=subprocess.STDOUT,
                               timeout=min(180, remaining), check=True)
            report = json.loads((physics / "physics_capture.json").read_text())
            ledger.record_sim_time(float(report["duration_s"]))
            config["baseline_physics"] = str(physics)
        baseline = load_baseline(config["reference"], config["baseline_physics"])
        audit = Path(config["baseline_physics"]) / "scissors_collider_audit.json"
        if audit.is_file():
            baseline["packet"]["physical_asset_audit"] = json.loads(audit.read_text())
        write_json(output / "observation_packet.json", baseline["packet"])
        write_json(output / "gpu_before_render.json", gpu_check(0))
        print("OBSERVER: rendering synchronized actual-state keyframes on GPU 0", flush=True)
        images = render_observations(config, baseline["snapshots"], output / "observation", ledger)
        print("OBSERVER: sending one image-and-trajectory analysis request; actions disabled", flush=True)
        analysis = request_json(baseline["packet"], images, observation_schema(), ledger=ledger,
            log_dir=output / "api", system_prompt=PROMPT, config_path=config["api_config"], observe_only=True)
        write_json(output / "observer_analysis.json", analysis)
        lines = ["# 第一轮：GPT 只观察", "", "本轮没有执行 GPT 提出的动作修改。", "", "## 阶段分析", ""]
        for segment in analysis.get("segments", []):
            lines += [f"- {segment['start_s']:.3f}–{segment['end_s']:.3f} 秒：{segment['intent']}"]
            lines += [f"  - {item}" for item in segment.get("evidence", [])]
        lines += ["", "## 失败假设", ""]
        confidence = {"high":"高", "medium":"中", "low":"低"}
        for hypothesis in analysis.get("failure_hypotheses", []):
            lines += [f"- {hypothesis['cause']}（置信度：{confidence.get(hypothesis['confidence'], '未知')}）"]
            lines += [f"  - {item}" for item in hypothesis.get("evidence", [])]
        lines += ["", "## 下一轮验证方向", ""]
        lines += ["- " + item for item in analysis.get("suggested_focus", [])]
        lines += ["", "## 留给后续试验的记录", ""]
        lines += ["- " + item for item in analysis.get("memory_notes", [])]
        with (output / "observer_analysis_zh.md").open("x", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
        status = "observer_complete"
        print(json.dumps(dict(status=status, budget=ledger.snapshot(), output=str(output)), ensure_ascii=False), flush=True)
    except Exception as error:
        status = "stopped_on_error"
        write_json(output / "observer_error.json", dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        write_json(output / "observer_report.json", dict(status=status, mode="observe_only",
            fresh_physics_requested=args.fresh_physics, physics_source=config["baseline_physics"],
            motion_modified=False, model_actions_executed=0, budget=ledger.snapshot()))


if __name__ == "__main__":
    main()
