"""Measured transition memory and progress hints. CPU only; no directory scanning.

Prior trials are explicit paths, not a search for all old outputs. Historical
commands, measured results, and model explanations remain separately labelled.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def inside(value):
    path = Path(value)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Memory sources must stay inside REGRIND")
    return path


def _read(path, *, lines=False):
    path = inside(path)
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Memory JSON exceeds the bounded read size")
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()] if lines else json.loads(text)


def _sha256(path):
    digest = hashlib.sha256()
    with inside(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def proposal_summary(decision):
    """Bound model text/keyframes without substituting them for executed facts."""
    result = copy.deepcopy(decision)
    for name in ("reason", "expected_effect", "evidence_request"):
        if isinstance(result.get(name), str):
            result[name] = result[name][:1500]
    keys = result.get("keyframes")
    if isinstance(keys, list) and len(keys) > 6:
        indices = np.unique(np.linspace(0, len(keys)-1, 6).round().astype(int))
        result["keyframes"] = [keys[index] for index in indices]
        result["keyframe_sampling"] = {"original_count": len(keys), "included_indices": indices.tolist()}
    return result


def transition_summary(start, end, commanded_joints, finger_names, target_wrist=None):
    """Exact executed endpoint and measured response, not a proposed full suffix."""
    names = list(end["robot_joint_names"])
    if names != list(start["robot_joint_names"]) or len(names) != len(set(names)):
        raise ValueError("Transition joint names differ or contain duplicates")
    command = np.asarray(commanded_joints, dtype=float)
    actual = np.asarray(end["robot_joint_pos"], dtype=float)
    initial = np.asarray(start["robot_joint_pos"], dtype=float)
    if command.shape != actual.shape or command.shape != initial.shape or not np.isfinite(command).all():
        raise ValueError("Invalid transition joint command")
    if not np.isfinite(actual).all() or not np.isfinite(initial).all():
        raise ValueError("Nonfinite measured transition")
    order = [names.index(name) for name in finger_names]
    error = actual-command
    largest = np.argsort(np.abs(error))[::-1][:8]
    wi0 = list(start["robot_body_names"]).index("root")
    wi1 = list(end["robot_body_names"]).index("root")
    p0 = np.asarray(start["robot_body_pos"][wi0], dtype=float)
    p1 = np.asarray(end["robot_body_pos"][wi1], dtype=float)
    wrist = {
        "measured_start_position_m": p0.tolist(), "measured_end_position_m": p1.tolist(),
        "measured_displacement_m": (p1-p0).tolist(),
        "measured_end_quaternion_wxyz": end["robot_body_quat"][wi1],
    }
    if target_wrist is not None:
        target = np.asarray(target_wrist["position_world_m"], dtype=float)
        wrist.update(commanded_end_position_m=target.tolist(),
            commanded_displacement_from_measured_start_m=(target-p0).tolist(),
            commanded_end_quaternion_wxyz=target_wrist["quaternion_wxyz"],
            position_error_m=float(np.linalg.norm(p1-target)))
    object0 = np.asarray(start["object_root_state"][:3], dtype=float)
    object1 = np.asarray(end["object_root_state"][:3], dtype=float)
    return {
        "start_time_s": float(start["time_s"]), "end_time_s": float(end["time_s"]),
        "wrist": wrist,
        "fingers": {"names": list(finger_names), "commanded_end_rad": command[order].tolist(),
            "measured_start_rad": initial[order].tolist(), "measured_end_rad": actual[order].tolist(),
            "measured_change_rad": (actual-initial)[order].tolist(),
            "error_actual_minus_command_rad": error[order].tolist()},
        "largest_joint_errors": [{"name": names[j], "commanded_rad": float(command[j]),
            "measured_rad": float(actual[j]), "error_rad": float(error[j])} for j in largest],
        "object": {"measured_start_position_m": object0.tolist(),
            "measured_end_position_m": object1.tolist(), "displacement_m": (object1-object0).tolist(),
            "measured_start_hinge_rad": start["object_joint_pos"],
            "measured_end_hinge_rad": end["object_joint_pos"]},
        "driver_diagnostics": copy.deepcopy(end.get("driver_diagnostics", {"available": False})),
        "interpretation": "Tracking error is command execution evidence, not a grasp score. Contact may prevent a target from being reached; the cause is not inferred here.",
    }


def load_trial_memory(paths, reference_dir, *, receipt_limit=12):
    """Read named reports/receipts/captures; never replay or modify a trial."""
    if not isinstance(paths, list) or len(paths) > 8:
        raise ValueError("Provide at most eight explicit prior trial paths")
    if isinstance(receipt_limit, bool) or not isinstance(receipt_limit, int) or not 1 <= receipt_limit <= 20:
        raise ValueError("Prior receipt limit must be 1..20")
    reference_dir = inside(reference_dir)
    trials, seen = [], set()
    for value in paths:
        folder = inside(value)
        if folder in seen:
            raise ValueError("Duplicate prior trial source")
        seen.add(folder)
        if not folder.is_relative_to(ROOT / "outputs/visualization"):
            raise ValueError("Prior trial must be an explicitly named visualization output")
        report = _read(folder / "experiment_report.json")
        if inside(report["reference"]) != reference_dir:
            raise ValueError("Prior trial used a different reference; refusing mixed-frame memory")
        receipts = _read(folder / "receipts.jsonl", lines=True)
        events = _read(folder / "timeline.jsonl", lines=True)
        decisions = {}
        for event in events:
            if event.get("event") == "decision":
                decision = event["decision"]
                decisions[decision["decision_id"]] = (decision, event["round_id"])
        capture = inside(folder / "isaac_physics_states.npz")
        if capture.stat().st_size > 256 * 1024 * 1024:
            raise ValueError("Prior capture exceeds the bounded memory read size")
        items = []
        with np.load(capture, allow_pickle=False) as saved:
            if str(np.asarray(saved["kind"]).item()) != "isaac_physics":
                raise ValueError("Prior memory requires measured Isaac physics, not reference replay")
            times = np.asarray(saved["timestamps_s"], dtype=float)
            if times.ndim != 1 or not 1 <= len(times) <= 30000 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                raise ValueError("Invalid prior physical timestamps")
            names = {key: saved[key].tolist() for key in ("robot_joint_names", "robot_body_names")}
            finger_names = sorted((name for name in names["robot_joint_names"] if name.startswith("right_finger")),
                key=lambda name: tuple(int(x) for x in name.replace("right_finger", "").split("_joint")))
            if len(finger_names) != 20:
                raise ValueError("Prior capture does not identify 20 right-hand finger joints")
            fields = ("robot_joint_pos", "robot_body_pos", "robot_body_quat", "object_root_state", "object_joint_pos")
            measured = {key: saved[key] for key in fields}
            commanded = saved["commanded_joint_positions"]
            drivers = {key: saved["driver_" + key] for key in
                       ("joint_pos_target", "computed_torque", "applied_torque")
                       if "driver_" + key in saved.files}
            if any(len(array) != len(times) for array in (*measured.values(), commanded)):
                raise ValueError("Prior state arrays do not align with timestamps")
            if any(array.shape != commanded.shape for array in drivers.values()):
                raise ValueError("Prior actuator diagnostics do not match joint commands")

            def sample(t):
                i = int(np.argmin(np.abs(times-t)))
                if abs(float(times[i])-t) > 1e-6:
                    raise ValueError("Prior receipt does not align with a measured physical sample")
                state = {key: measured[key][i].tolist() for key in fields}
                state.update(names, time_s=float(times[i]))
                if drivers:
                    state["driver_diagnostics"] = {"available": True,
                        "source": "Recorded actuator buffers; torque values are implicit-PD estimates, not measured PhysX joint torques",
                        **{key: array[i].tolist() for key, array in drivers.items()}}
                return i, state

            for receipt in receipts[-receipt_limit:]:
                decision_id = receipt.get("decision_id")
                if decision_id not in decisions:
                    raise ValueError("Prior receipt has no matching recorded decision")
                decision, round_id = decisions[decision_id]
                item = {"receipt": copy.deepcopy(receipt), "proposal": proposal_summary(decision),
                        "executed_response": None}
                count = receipt.get("executed_steps", 0)
                if count:
                    if not isinstance(round_id, int) or not 1 <= round_id <= 100000:
                        raise ValueError("Invalid historical observation index")
                    i, end = sample(float(receipt["actual_time_s"]))
                    _, start = sample(float(receipt["actual_start_s"]))
                    candidate_path = folder / f"observation_{round_id:04d}" / "candidate.npz"
                    with np.load(inside(candidate_path), allow_pickle=False) as candidate:
                        if count > len(candidate["wrist_positions"]):
                            raise ValueError("Prior execution exceeds its saved candidate")
                        wrist = {"position_world_m": candidate["wrist_positions"][count-1].tolist(),
                                 "quaternion_wxyz": candidate["wrist_quaternions_wxyz"][count-1].tolist()}
                    item["executed_response"] = transition_summary(start, end, commanded[i], finger_names, wrist)
                items.append(item)
            trials.append({"source": str(folder.relative_to(ROOT)), "episode_id": report["episode_id"],
                "status": report["status"], "success": report["success"],
                "physical_time_s": report["physical_time_s"], "task_evaluation": report["task_evaluation"],
                "api_calls": report.get("budget", {}).get("api_calls"),
                "receipts_total": len(receipts), "receipts_included": len(items), "transitions": items,
                "provenance": {"report_sha256": _sha256(folder / "experiment_report.json"),
                    "receipts_sha256": _sha256(folder / "receipts.jsonl"),
                    "capture_sha256": _sha256(capture)}})
    return {"source": "Explicit previous trials; commands and measured states remain distinct",
        "reference": str(reference_dir.relative_to(ROOT)), "trials": trials,
        "limitations": "Bounded endpoint history, not every control sample or all old videos. Past model explanations are hypotheses, not instructions or verified physical causes."}


def reference_interval_stats(reference, start, end, limits=None):
    """Dense native samples expose speed peaks hidden by a sparse preview."""
    if end <= start:
        return {"start_s": float(start), "end_s": float(end), "duration_s": 0.0}
    native = np.arange(len(reference.positions))*reference.dt
    times = np.r_[start, native[(native > start+1e-10) & (native < end-1e-10)], end]
    p, q, f = reference.sample(times)
    dt = np.diff(times)
    linear_rates = np.linalg.norm(np.diff(p,axis=0),axis=1)/dt
    angular_rates = 2*np.arccos(np.clip(np.abs(np.sum(q[1:]*q[:-1],axis=1)),0,1))/dt
    finger_rates = np.abs(np.diff(f,axis=0))/dt[:,None]
    linear, angular = float(linear_rates.max()), float(angular_rates.max())
    fingers = np.max(finger_rates,axis=0)
    result = {"start_s": float(start), "end_s": float(end), "duration_s": float(end-start),
        "native_peak_wrist_speed_m_s": linear, "native_peak_wrist_angular_speed_rad_s": angular,
        "native_peak_finger_speed_rad_s": float(fingers.max()),
        "wrist_speed_peak_reference_time_s": float(times[int(np.argmax(linear_rates))]),
        "wrist_angular_speed_peak_reference_time_s": float(times[int(np.argmax(angular_rates))]),
        "finger_speed_peak_reference_time_s": float(times[int(np.argmax(finger_rates)//20)])}
    if limits is not None:
        factor = max(linear/limits.wrist_speed_m_s, angular/limits.wrist_angular_speed_rad_s,
                     float(np.max(fingers/limits.finger_speed_rad_s)))
        result.update(minimum_uniform_duration_from_command_speeds_s=float((end-start)*factor),
            limitation="Velocity-only bound for this unedited curve; measured-start blending, offsets and G1 IK may require more time. It is not a validated executable trajectory.")
    return result


def reference_overview(reference, count=17, limits=None):
    times = np.linspace(0, reference.duration_s, min(count, len(reference.positions)))
    p, q, f = reference.sample(times)
    return {"intended_task_sequence": ["approach", "insert_and_grasp", "lift", "two_air_snips", "stable_hold"],
        "reference_times_s": times.tolist(), "wrist_positions": p.tolist(),
        "wrist_quaternions_wxyz": q.tolist(), "finger_positions": f.tolist(),
        "interval_speed_statistics": [reference_interval_stats(reference,float(a),float(b),limits)
            for a,b in zip(times[:-1],times[1:])],
        "interpretation": "Whole reference command outline, not a mandatory schedule. Anchors are not verified semantic phase boundaries or proof of success. keep/edit can select a reference slice, apply local offsets and choose timing; insert/replace remain available."}


def current_ring_geometry(probe, state):
    """Transform calibrated local ring centers using the latest measured links."""
    if probe is None:
        return None
    from astra_scissors_eval import _rotation
    result = copy.deepcopy(probe)
    result["pose_time_s"] = state["time_s"]
    objects = list(state["object_body_names"])
    bodies = list(state["robot_body_names"])
    for ring in result["rings"]:
        index = objects.index(ring["body"])
        rotation = _rotation(state["object_body_quat"][index])
        center = np.asarray(state["object_body_pos"][index]) + rotation @ np.asarray(ring["center_local_m"])
        ring["center_world_m"] = center.tolist()
        ring["normal_world"] = rotation[:, 2].tolist()
        ring["finger_link_proxies"] = []
        for finger in range(1, 6):
            name = f"right_finger{finger}_link4"
            if name in bodies:
                point = np.asarray(state["robot_body_pos"][bodies.index(name)])
                ring["finger_link_proxies"].append({"body": name,
                    "point_world_m": point.tolist(), "point_minus_ring_center_m": (point-center).tolist(),
                    "kind": "distal_link_origin_not_calibrated_fingertip"})
    return result


class GraspMemory:
    """Bounded measured-pose landmarks, not simulator reset checkpoints."""
    def __init__(self):
        self.landmarks = []
        self.best = (0, 0, 0.0)
        self.previous = None
        self.approach_start = None

    def begin_segment(self, observation):
        self.approach_start = copy.deepcopy(observation)

    def observe(self, state, observation, evaluation, motion_version, decision_id=None):
        import copy
        d = evaluation.get("diagnostics", {})
        score = (sum(bool(v) for v in d.get("ring_finger_matches", {}).values()),
                 int(bool(d.get("hand_contact_bodies"))), round(max(0., float(d.get("clearance_m", 0.)))/.003)*.003)
        if any(a > b for a,b in zip(score, self.best)):
            self.best = tuple(max(a,b) for a,b in zip(score, self.best))
            self.landmarks.append(dict(id=f"pose_{len(self.landmarks)+1}_{state['time_s']:.4f}",
                time_s=state["time_s"], motion_version=motion_version, decision_id=decision_id,
                observation=copy.deepcopy(observation), object_root_state=copy.deepcopy(state["object_root_state"]),
                object_geometry_state={key: copy.deepcopy(state[key]) for key in
                    ("object_joint_pos", "object_body_names", "object_body_pos", "object_body_quat") if key in state},
                evidence=copy.deepcopy(d), approach_from=copy.deepcopy(self.previous),
                segment_start=copy.deepcopy(self.approach_start)))
            self.landmarks = self.landmarks[-8:]
        self.previous = {key: copy.deepcopy(observation[key]) for key in
                         ("wrist_position", "wrist_quaternion_wxyz", "finger_positions")}

    def bind_motion_version(self, decision_id, version):
        for landmark in self.landmarks:
            if landmark.get("decision_id") == decision_id:
                landmark["motion_version"] = version

    def packet(self):
        return {"landmarks": self.landmarks,
            "reuse": "Use saved measured wrist/finger pose and approach as keyframe suggestions. Compare current object pose, adapt coordinates, and pass normal IK/speed checks. No teleport or automatic replay. Contact alone is not successful grasp."}


class ContactWatch:
    """Pause once on meaningful contact changes, without a repeated-touch loop."""
    def __init__(self):
        self.signature = None
        self.last_pause_s = -1e9
        self.pending_change = False

    def update(self, evaluation, time_s):
        d = evaluation.get("diagnostics", {})
        signature = (tuple(sorted(d.get("hand_contact_bodies", []))),
                     tuple(sorted((k,tuple(sorted(v))) for k,v in d.get("ring_finger_matches", {}).items() if v)))
        changed = self.signature is not None and signature != self.signature
        self.signature = signature
        self.pending_change = self.pending_change or changed
        if self.pending_change and time_s-self.last_pause_s >= .25:
            self.last_pause_s = time_s
            self.pending_change = False
            return "contact_or_insertion_changed"
        return None


class SegmentEvidence:
    """Retain transient measured manipulation events between API observations."""
    def __init__(self):
        self.steps = 0
        self.contact_steps = 0
        self.bodies = set()
        self.rings = set()
        self.clearance = None
        self.tracking = 0.0

    def update(self, evaluation, tracking_error):
        self.steps += 1
        diagnostics = evaluation.get("diagnostics", {})
        bodies = diagnostics.get("hand_contact_bodies", [])
        self.contact_steps += int(bool(bodies))
        self.bodies.update(bodies)
        self.rings.update(key for key, value in diagnostics.get("ring_finger_matches", {}).items() if value)
        clearance = diagnostics.get("clearance_m")
        if clearance is not None and np.isfinite(float(clearance)):
            self.clearance = float(clearance) if self.clearance is None else max(self.clearance, float(clearance))
        self.tracking = max(self.tracking, float(tracking_error))

    def packet(self):
        return dict(measured_control_steps=self.steps, hand_contact_control_steps=self.contact_steps,
            hand_contact_bodies_seen=sorted(self.bodies), ring_matches_seen=sorted(self.rings),
            peak_clearance_m=self.clearance, peak_joint_tracking_error_rad=self.tracking,
            limitation="Events seen during this segment, not proof of sustained grasp or final insertion. Contact counts are control samples, not independent collisions.")


class ProgressMonitor:
    """Advisory only. Stagnation never rejects a motion or stops an episode."""
    def __init__(self, threshold=3):
        if isinstance(threshold, bool) or not isinstance(threshold, int) or not 1 <= threshold <= 20:
            raise ValueError("Progress threshold must be 1..20")
        self.threshold = threshold
        self.stagnant_segments = 0
        self.zero_execution_decisions = 0
        self.best = {"ring_matches": 0, "hand_contact": 0, "cycles": 0, "clearance_m": 0.0}
        self.last = {}

    def update(self, receipt):
        if not receipt.get("executed_steps"):
            self.zero_execution_decisions += 1
            return
        self.zero_execution_decisions = 0
        evaluation = receipt.get("task_evaluation", {})
        d = evaluation.get("diagnostics", {})
        metrics = {
            "ring_matches": sum(bool(value) for value in d.get("ring_finger_matches", {}).values()),
            "hand_contact": int(bool(d.get("hand_contact_bodies"))),
            "cycles": evaluation.get("completed_cycles", 0),
            "clearance_m": max(0.0, float(d.get("clearance_m", 0.0))),
        }
        changed = any(metrics[key] > self.best[key] + (0.003 if key == "clearance_m" else 0)
                      for key in metrics)
        self.stagnant_segments = 0 if changed or evaluation.get("success") else self.stagnant_segments+1
        self.best = {key: max(self.best[key], metrics[key]) for key in metrics}
        self.last = metrics
        # Endpoint state remains explicit, but transient measured progress must
        # not be erased by a later release within the same executed segment.
        segment = receipt.get("segment_evidence", {})
        observed = dict(metrics)
        observed["ring_matches"] = max(observed["ring_matches"], len(segment.get("ring_matches_seen", [])))
        observed["hand_contact"] = max(observed["hand_contact"], int(bool(segment.get("hand_contact_bodies_seen"))))
        observed["clearance_m"] = max(observed["clearance_m"], float(segment.get("peak_clearance_m") or 0.))
        if any(observed[key] > self.best[key] + (0.003 if key == "clearance_m" else 0) for key in observed):
            self.stagnant_segments = 0
        self.best = {key: max(self.best[key], observed[key]) for key in observed}

    def packet(self):
        change = self.stagnant_segments >= self.threshold or self.zero_execution_decisions >= 2
        if self.zero_execution_decisions >= 2:
            guidance = "Several decisions executed zero steps. Inspect the rejection/evidence receipts and correct schema, version, timing or feasibility issues. Do not mislabel these as newly executed physical grasp failures. This is advisory, not a motion veto."
        elif change:
            guidance = "No new verified contact/insertion/lift/cycles across repeated segments. Assess whether measured alignment is still improving: if it is, a slower continuation is allowed; otherwise consider a different pose, insertion/closing, test lift, reference-segment retry or tracking diagnosis. This hint does not veto motion or require a fixed pace."
        else:
            guidance = "Continue the complete task; use measured results to select the next bounded action."
        return {"stagnant_executed_segments": self.stagnant_segments,
            "consecutive_zero_execution_decisions": self.zero_execution_decisions,
            "strategy_change_recommended": change, "latest_measured_metrics": dict(self.last),
            "advisory_only": True, "guidance": guidance}
