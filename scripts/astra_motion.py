"""CPU-only, bounded trajectory proposals for the Astra scissors experiment.

No simulator, renderer, network client, or GPU library is imported here. A
candidate contains targets, never measured motion or commands for the scissors.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

# PhysX may report a constrained joint a few microradians beyond its boundary.
# Preserve the raw measurement; project only candidate commands, explicitly
# logged, and reject excursions larger than this fixed numerical tolerance.
FINGER_LIMIT_NUMERICAL_TOLERANCE_RAD = 1e-5


class MotionError(ValueError):
    """A proposal was rejected without changing the reference or execution cursor."""


def _array(value, shape, name):
    try:
        raw = np.asarray(value, dtype=object)
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) for x in raw.flat):
            raise MotionError(f"{name}: array entries must be JSON numbers")
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MotionError(f"{name}: expected numeric array") from exc
    if arr.shape != shape or not np.all(np.isfinite(arr)):
        raise MotionError(f"{name}: expected finite shape {shape}, got {arr.shape}")
    return arr.copy()


def _number(value, name, positive=False):
    if isinstance(value, (bool, str)) or not isinstance(value, (int, float, np.number)):
        raise MotionError(f"{name}: expected a finite number")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise MotionError(f"{name}: invalid value")
    return value


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise MotionError(f"{name}: expected integer >= {minimum}")
    return int(value)


def _quaternion(value, name):
    q = _array(value, (4,), name)
    norm = np.linalg.norm(q)
    if abs(norm - 1.0) > 1e-3:
        raise MotionError(f"{name}: quaternion must have unit norm within 0.001")
    return q / norm


def _multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


def _inverse(q):
    return q * np.array([1., -1., -1., -1.])


def _rotvec(v):
    angle = math.hypot(*v)
    if not math.isfinite(angle):
        raise MotionError("rotation vector magnitude is not finite")
    if angle < 1e-12:
        return np.array([1., 0., 0., 0.])
    return np.r_[math.cos(angle / 2), v * math.sin(angle / 2) / angle]


def _slerp(a, b, fraction):
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    dot = min(1., max(-1., dot))
    if dot > 0.9995:
        q = a + fraction * (b-a)
        return q / np.linalg.norm(q)
    theta = math.acos(dot)
    return (math.sin((1-fraction)*theta)*a + math.sin(fraction*theta)*b) / math.sin(theta)


def _interpolate(times, positions, quaternions, fingers, sample_times):
    p = np.array([np.interp(sample_times, times, positions[:, j]) for j in range(3)]).T
    f = np.array([np.interp(sample_times, times, fingers[:, j]) for j in range(20)]).T
    qs = []
    for t in sample_times:
        left = max(0, min(len(times)-2, int(np.searchsorted(times, t, side="right"))-1))
        u = (t-times[left]) / (times[left+1]-times[left])
        qs.append(_slerp(quaternions[left], quaternions[left+1], min(1., max(0., u))))
    return p, np.asarray(qs), f


@dataclass(frozen=True)
class MotionReference:
    positions: np.ndarray
    quaternions_wxyz: np.ndarray
    finger_positions: np.ndarray
    finger_names: tuple[str, ...]
    dt: float

    def __post_init__(self):
        n = len(self.positions)
        if n < 2:
            raise MotionError("reference requires at least two states")
        arrays = {
            "positions": _array(self.positions, (n, 3), "reference positions"),
            "quaternions_wxyz": np.array([_quaternion(q, "reference quaternion") for q in self.quaternions_wxyz]),
            "finger_positions": _array(self.finger_positions, (n, 20), "reference fingers"),
        }
        if arrays["quaternions_wxyz"].shape != (n, 4):
            raise MotionError("reference quaternion count mismatch")
        names = tuple(str(x) for x in self.finger_names)
        if len(names) != 20 or len(set(names)) != 20:
            raise MotionError("reference requires 20 unique ordered finger names")
        for name, arr in arrays.items():
            # Immutable bytes backing prevents callers re-enabling array writes.
            arr = np.frombuffer(arr.tobytes(), dtype=arr.dtype).reshape(arr.shape)
            object.__setattr__(self, name, arr)
        object.__setattr__(self, "finger_names", names)
        object.__setattr__(self, "dt", _number(self.dt, "dt", positive=True))

    @property
    def duration_s(self):
        return (len(self.positions)-1) * self.dt

    @classmethod
    def from_npz(cls, path, dt=None):
        """Load only explicitly supplied NPZ; no directory lookup and no pickle."""
        with np.load(Path(path), allow_pickle=False) as data:
            if dt is None:
                if "dt" not in data:
                    raise MotionError("reference NPZ has no dt; supply explicit dt")
                dt = float(np.asarray(data["dt"]).item())
            return cls(data["wrist_target_pos"], data["wrist_target_quat"],
                       data["finger_joint_positions"], tuple(data["finger_joint_names"].tolist()), dt)

    def sample(self, times):
        times = np.asarray(times, dtype=float)
        if not np.all(np.isfinite(times)) or np.any(times < -1e-9) or np.any(times > self.duration_s+1e-9):
            raise MotionError("reference time is outside the recorded interval")
        return _interpolate(np.arange(len(self.positions))*self.dt, self.positions,
                            self.quaternions_wxyz, self.finger_positions, times)


@dataclass(frozen=True)
class MotionLimits:
    finger_lower: np.ndarray
    finger_upper: np.ndarray
    finger_speed_rad_s: np.ndarray
    workspace_lower: np.ndarray
    workspace_upper: np.ndarray
    wrist_speed_m_s: float
    wrist_angular_speed_rad_s: float
    max_candidate_steps: int = 1200

    def __post_init__(self):
        for name, count in (("finger_lower",20), ("finger_upper",20), ("finger_speed_rad_s",20),
                            ("workspace_lower",3), ("workspace_upper",3)):
            arr = _array(getattr(self, name), (count,), name)
            object.__setattr__(self, name, np.frombuffer(arr.tobytes(), dtype=arr.dtype))
        if np.any(self.finger_lower >= self.finger_upper) or np.any(self.workspace_lower >= self.workspace_upper):
            raise MotionError("lower limits must be strictly below upper limits")
        if np.any(self.finger_speed_rad_s <= 0):
            raise MotionError("finger speeds must be positive")
        for name in ("wrist_speed_m_s", "wrist_angular_speed_rad_s"):
            object.__setattr__(self, name, _number(getattr(self, name), name, positive=True))
        _integer(self.max_candidate_steps, "max_candidate_steps", 1)


def decision_json_schema():
    """Responses strict JSON schema: every field required, unused fields null."""
    def vector(n):
        return {"type":"array", "items":{"type":"number"}, "minItems":n, "maxItems":n}
    def nullable(spec):
        return {"anyOf":[spec, {"type":"null"}]}
    key = {"t_s":{"type":"number"}, "position_world_m":vector(3),
           "quaternion_wxyz":vector(4), "finger_positions_rad":vector(20)}
    props = {
        "decision_id":{"type":"string"}, "episode_id":{"type":"string"},
        "observation_id":{"type":"string"}, "step_id":{"type":"integer"},
        "trajectory_version":{"type":"integer"},
        "action":{"type":"string", "enum":["keep","edit","replace","insert","stop","request_evidence"]},
        "reason":{"type":"string"}, "expected_effect":{"type":"string"},
        "execute_steps":nullable({"type":"integer"}), "duration_s":nullable({"type":"number"}),
        "transition_s":nullable({"type":"number"}),
        "delta_position_world_m":nullable(vector(3)),
        "delta_rotation_world_rotvec_rad":nullable(vector(3)), "finger_delta_rad":nullable(vector(20)),
        "keyframes":nullable({"type":"array", "items":{"type":"object", "properties":key,
            "required":list(key), "additionalProperties":False}}),
        "reference_start_s":nullable({"type":"number"}),
        "motion_base_version":nullable({"type":"integer"}),
        "reference_end_s":nullable({"type":"number"}), "evidence_request":nullable({"type":"string"}),
    }
    return {"type":"object", "properties":props, "required":list(props), "additionalProperties":False}


def action_spec(reference, limits):
    return {
        "coordinate_frame":"world", "position_unit":"metres", "angle_unit":"radians",
        "quaternion":"wxyz; unit norm tolerance 0.001 then normalized; shortest-arc SLERP",
        "rotation_delta":"world-axis rotation vector; q_new = Exp(delta) * q_old; never quaternion addition",
        "finger_names":list(reference.finger_names), "dt":reference.dt,
        "reference_duration_s":reference.duration_s,
        "sampling":"duration_s must be an integer multiple of dt; targets start at dt; t=0 is measured state",
        "keep_edit":"Preserve working-template wrist/finger curves. Edit offsets are incremental and persist across the entire template, including future fingers: use replace for interval-local changes or insert for temporary moves. Null reference_start_s starts at the current cursor; an explicit start selects an earlier/later segment. Null reference_end_s uses native template timing; an explicit end retimes over duration_s. transition_s joins measured state; physics never rewinds.",
        "keyframes":"insert/replace: complete 3+4+20 channels at each point; strictly increasing t_s>0; last t_s=duration_s",
        "insert":"reference cursor pauses; transition_s and reference_end_s must be null",
        "replace":"reference_end_s explicitly maps the whole candidate duration linearly to reference time",
        "commit":"Only executed prefix advances physical state and reference cursor. After nonzero execution, edit saves incremental offsets across the working template; replace saves its planned reference interval. Unexecuted targets are not measurements and must be checked again. insert is temporary.",
        "motion_base_version":"Null uses latest working template; integer selects a saved template version, including 0 for original. Reverting never rewinds physical state. Deltas apply to the selected template, not always original.",
        "limits":{"workspace_lower":limits.workspace_lower.tolist(), "workspace_upper":limits.workspace_upper.tolist(),
            "finger_lower":limits.finger_lower.tolist(), "finger_upper":limits.finger_upper.tolist(),
            "finger_speed_rad_s":limits.finger_speed_rad_s.tolist(), "wrist_speed_m_s":limits.wrist_speed_m_s,
            "wrist_angular_speed_rad_s":limits.wrist_angular_speed_rad_s, "max_candidate_steps":limits.max_candidate_steps},
        "validation":"reject violations; no automatic retiming. Explicit reference_start_s selects keep/edit reference slices; reference_end_s may retime keep/edit/replace. keep has no deltas; edit needs at least one non-null delta; unused fields null",
        "numerical_finger_limits":{
            "max_projection_rad":FINGER_LIMIT_NUMERICAL_TOLERANCE_RAD,
            "policy":"Raw measurements unchanged. Only sub-tolerance finger command excursions are projected to exact limits and recorded in receipt; larger excursions reject."},
        "success":"targets never prove physical grasping; verify measured object motion separately",
    }


@dataclass(frozen=True)
class PreparedSegment:
    candidate_id: str
    positions: np.ndarray
    quaternions_wxyz: np.ndarray
    finger_positions: np.ndarray
    sample_times_s: np.ndarray
    reference_times_s: np.ndarray
    sample_dt: float
    execute_steps: int
    receipt: dict[str, Any]

    @property
    def n_steps(self):
        return len(self.sample_times_s)


class MotionSession:
    def __init__(self, reference, limits, episode_id):
        if not isinstance(episode_id, str) or not episode_id:
            raise MotionError("episode_id must be non-empty")
        self.reference, self.limits, self.episode_id = reference, limits, episode_id
        self.trajectory_version = 0
        self.reference_time_s = 0.
        self.candidate_time_s = 0.
        self.actual_time_s = None
        self._latest_observation = None
        self._seen_decisions = set()
        self._pending = None
        self.stopped = False
        self.motion_versions = [reference]
        self.motion_version_details = [dict(version=0, parent=None, action="original", decision_id=None)]

    def working_motion(self):
        return {"current_version": len(self.motion_versions)-1,
                "available_versions": list(range(len(self.motion_versions))),
                "version_details": list(self.motion_version_details),
                "policy": "Null motion_base_version uses the latest saved motion. Select an earlier version to revert the motion template, never the physical state. Saved targets are plans, not proof of grasp."}

    def _observation(self, obs):
        for key in ("observation_id","episode_id","step_id","actual_time_s","wrist_position",
                    "wrist_quaternion_wxyz","finger_positions"):
            if key not in obs:
                raise MotionError(f"observation missing {key}")
        if obs["episode_id"] != self.episode_id:
            raise MotionError("observation episode mismatch")
        if not isinstance(obs["observation_id"], str) or not obs["observation_id"]:
            raise MotionError("invalid observation_id")
        step = _integer(obs["step_id"], "observation step_id")
        actual = _number(obs["actual_time_s"], "actual_time_s")
        if actual < 0:
            raise MotionError("actual_time_s must be nonnegative")
        return dict(observation_id=obs["observation_id"], episode_id=self.episode_id, step_id=step,
                    actual_time_s=actual, wrist_position=_array(obs["wrist_position"],(3,),"actual position"),
                    wrist_quaternion_wxyz=_quaternion(obs["wrist_quaternion_wxyz"],"actual quaternion"),
                    finger_positions=_array(obs["finger_positions"],(20,),"actual fingers"))

    @staticmethod
    def _same_observation(a, b):
        return (all(a[k] == b[k] for k in ("observation_id","episode_id","step_id","actual_time_s")) and
                all(np.array_equal(a[k],b[k]) for k in ("wrist_position","wrist_quaternion_wxyz","finger_positions")))

    def prepare(self, decision, observation):
        if self.stopped:
            raise MotionError("episode already stopped")
        if self._pending is not None:
            raise MotionError("commit the pending candidate before proposing another")
        if not isinstance(decision, dict) or set(decision) != set(decision_json_schema()["required"]):
            raise MotionError("decision fields must exactly match decision_json_schema")
        obs = self._observation(observation)
        if self._latest_observation is not None and not self._same_observation(obs, self._latest_observation):
            raise MotionError("observation does not match last committed physical state")
        for field in ("decision_id", "episode_id", "observation_id", "reason", "expected_effect"):
            if not isinstance(decision[field], str) or not decision[field]:
                raise MotionError(f"{field} must be a non-empty string")
        for field in ("step_id", "trajectory_version"):
            _integer(decision[field], field)
        if decision["episode_id"] != self.episode_id or decision["observation_id"] != obs["observation_id"]:
            raise MotionError("decision episode/observation mismatch")
        if decision["step_id"] != obs["step_id"] or decision["trajectory_version"] != self.trajectory_version:
            raise MotionError("stale decision step/version")
        if decision["decision_id"] in self._seen_decisions:
            raise MotionError("duplicate decision_id")
        action = decision["action"]
        if action not in ("keep","edit","replace","insert","stop","request_evidence"):
            raise MotionError("unknown action")
        common = {"decision_id","episode_id","observation_id","step_id","trajectory_version","action","reason","expected_effect","motion_base_version"}
        base_version = decision["motion_base_version"]
        if base_version is None:
            base_version = len(self.motion_versions)-1
        base_version = _integer(base_version, "motion_base_version")
        if base_version >= len(self.motion_versions):
            raise MotionError("unknown motion_base_version")
        base = self.motion_versions[base_version]
        next_reference = base
        if action in ("insert", "stop", "request_evidence") and decision["motion_base_version"] is not None:
            raise MotionError("motion_base_version must be null for temporary insert, stop or evidence")
        allowed = {"keep":{"duration_s","transition_s","execute_steps","reference_start_s","reference_end_s"},
                   "edit":{"duration_s","transition_s","execute_steps","reference_start_s","reference_end_s","delta_position_world_m","delta_rotation_world_rotvec_rad","finger_delta_rad"},
                   "insert":{"duration_s","execute_steps","keyframes"},
                   "replace":{"duration_s","execute_steps","keyframes","reference_end_s"},
                   "stop":set(), "request_evidence":{"evidence_request"}}[action]
        for field in set(decision)-common-allowed:
            if decision[field] is not None:
                raise MotionError(f"{field} must be null for {action}")
        receipt = {"decision_id":decision["decision_id"], "episode_id":self.episode_id, "action":action,
                   "trajectory_version":self.trajectory_version, "reference_start_s":self.reference_time_s,
                   "actual_start_s":obs["actual_time_s"], "retimed":False, "clipped":False}
        receipt["motion_base_version"] = base_version
        if action in ("stop","request_evidence"):
            if action == "request_evidence" and (not isinstance(decision["evidence_request"],str) or not decision["evidence_request"]):
                raise MotionError("request_evidence needs a non-empty evidence_request")
            self._seen_decisions.add(decision["decision_id"])
            self._latest_observation = obs
            self.actual_time_s = obs["actual_time_s"]
            self.stopped = action == "stop"
            return {**receipt, "status":action, "evidence_request":decision["evidence_request"], "executed_steps":0}
        duration = _number(decision["duration_s"], "duration_s", positive=True)
        n_float = duration/self.reference.dt
        if n_float > self.limits.max_candidate_steps+1e-7:
            raise MotionError("candidate exceeds max_candidate_steps")
        n = round(n_float)
        if n < 1 or abs(n_float-n) > 1e-6:
            raise MotionError("duration_s must be an integer multiple of dt")
        execute = _integer(decision["execute_steps"], "execute_steps", 1)
        if execute > n:
            raise MotionError("execute_steps exceeds candidate length")
        times = np.arange(n+1)*self.reference.dt
        if action in ("keep","edit"):
            transition = _number(decision["transition_s"], "transition_s", positive=True)
            if transition > duration:
                raise MotionError("transition_s exceeds duration_s")
            start = self.reference_time_s if decision["reference_start_s"] is None else _number(
                decision["reference_start_s"], "reference_start_s")
            if not 0 <= start < self.reference.duration_s:
                raise MotionError("keep/edit reference_start_s must select a valid reference segment")
            receipt.update(reference_start_s=start, previous_reference_cursor_s=self.reference_time_s,
                           reference_reselected=abs(start-self.reference_time_s) > 1e-9)
            end = decision["reference_end_s"]
            if end is None:
                ref_times = start + times
            else:
                end = _number(end, "reference_end_s")
                if end <= start or end > self.reference.duration_s + 1e-9:
                    raise MotionError("keep/edit reference_end_s must be after the selected start within reference duration")
                ref_times = start + (end-start)*times/duration
                receipt["retimed"] = abs(end-start-duration) > 1e-9
            p,q,f = base.sample(ref_times)
            if action == "edit":
                saved_p, saved_q, saved_f = base.positions.copy(), base.quaternions_wxyz.copy(), base.finger_positions.copy()
                edits = ("delta_position_world_m","delta_rotation_world_rotvec_rad","finger_delta_rad")
                if all(decision[x] is None for x in edits):
                    raise MotionError("edit needs at least one non-null change")
                if decision[edits[0]] is not None:
                    p += _array(decision[edits[0]], (3,), edits[0])
                    saved_p += _array(decision[edits[0]], (3,), edits[0])
                if decision[edits[1]] is not None:
                    delta_q = _rotvec(_array(decision[edits[1]], (3,), edits[1]))
                    q = np.array([_multiply(delta_q, x) for x in q])
                    saved_q = np.array([_multiply(delta_q, x) for x in saved_q])
                if decision[edits[2]] is not None:
                    f += _array(decision[edits[2]], (20,), edits[2])
                    saved_f += _array(decision[edits[2]], (20,), edits[2])
                next_reference = MotionReference(saved_p, saved_q, saved_f, base.finger_names, base.dt)
                # Global offsets must not poison an unseen future part of the
                # saved template. Timing feasibility is checked per proposal.
                if (np.any(saved_p < self.limits.workspace_lower-1e-9) or
                        np.any(saved_p > self.limits.workspace_upper+1e-9)):
                    raise MotionError("persistent edit puts another template interval outside wrist workspace; use local replace")
                if (np.any(saved_f < self.limits.finger_lower-FINGER_LIMIT_NUMERICAL_TOLERANCE_RAD) or
                        np.any(saved_f > self.limits.finger_upper+FINGER_LIMIT_NUMERICAL_TOLERANCE_RAD)):
                    raise MotionError("persistent edit puts another template interval outside finger joint limits; use local replace")
            u = np.minimum(times/transition, 1.)
            weight = u*u*(3-2*u)
            p += (1-weight[:,None])*(obs["wrist_position"]-p[0]).copy()
            f += (1-weight[:,None])*(obs["finger_positions"]-f[0]).copy()
            initial_error = _multiply(obs["wrist_quaternion_wxyz"], _inverse(q[0]))
            q = np.array([_multiply(_slerp(initial_error,np.array([1.,0.,0.,0.]),w), x) for w,x in zip(weight,q)])
        else:
            keys = decision["keyframes"]
            if not isinstance(keys, list) or not keys or len(keys) > self.limits.max_candidate_steps:
                raise MotionError("keyframes must be a non-empty bounded list")
            kt, kp, kq, kf = [0.], [obs["wrist_position"]], [obs["wrist_quaternion_wxyz"]], [obs["finger_positions"]]
            for key in keys:
                if not isinstance(key,dict) or set(key) != {"t_s","position_world_m","quaternion_wxyz","finger_positions_rad"}:
                    raise MotionError("each keyframe must provide exactly time, position, rotation and fingers")
                t = _number(key["t_s"], "keyframe t_s", positive=True)
                if t <= kt[-1] or t > duration+1e-9:
                    raise MotionError("keyframe times must strictly increase within duration")
                kt.append(t); kp.append(_array(key["position_world_m"],(3,),"keyframe position"))
                kq.append(_quaternion(key["quaternion_wxyz"],"keyframe quaternion"))
                kf.append(_array(key["finger_positions_rad"],(20,),"keyframe fingers"))
            if abs(kt[-1]-duration) > 1e-9:
                raise MotionError("last keyframe must be at duration_s")
            # Check the actual piecewise curve, not only sampled targets: short
            # or out-of-bounds between-sample excursions must also be rejected.
            self._validate(np.asarray(kp),np.asarray(kq),np.asarray(kf),np.diff(kt))
            p,q,f = _interpolate(np.asarray(kt),np.asarray(kp),np.asarray(kq),np.asarray(kf),times)
            if action == "insert":
                ref_times = np.full(n+1,self.reference_time_s)
            else:
                end = _number(decision["reference_end_s"],"reference_end_s")
                if end <= self.reference_time_s or end > self.reference.duration_s+1e-9:
                    raise MotionError("replace reference_end_s must advance within reference duration")
                ref_times = self.reference_time_s+(end-self.reference_time_s)*times/duration
                receipt["retimed"] = abs(end-self.reference_time_s-duration) > 1e-9
                grid = np.arange(len(base.positions))*base.dt
                mask = (grid > self.reference_time_s) & (grid <= end)
                mapped = (grid[mask]-self.reference_time_s)*duration/(end-self.reference_time_s)
                saved_p, saved_q, saved_f = base.positions.copy(), base.quaternions_wxyz.copy(), base.finger_positions.copy()
                patch = _interpolate(times, p, q, f, mapped)
                saved_p[mask], saved_q[mask], saved_f[mask] = patch
                next_reference = MotionReference(saved_p, saved_q, saved_f, base.finger_names, base.dt)
        self._validate(p,q,f,np.full(n,self.reference.dt))
        bounded_f = np.clip(f[1:],self.limits.finger_lower,self.limits.finger_upper)
        projection_max = float(np.max(np.abs(bounded_f-f[1:])))
        f[1:] = bounded_f
        # Check speeds again using the unchanged measured t=0 and the exact
        # bounded targets that will actually be sent to the robot controller.
        self._validate(p,q,f,np.full(n,self.reference.dt))
        receipt.update(status="prepared", candidate_id=decision["decision_id"], candidate_duration_s=duration,
                       clipped=projection_max > 0, numerical_finger_projection_max_rad=projection_max,
                       numerical_finger_projection_limit_rad=FINGER_LIMIT_NUMERICAL_TOLERANCE_RAD,
                       raw_measurement_preserved=True,
                       retiming_policy="explicit_request_only; physical time is never reset",
                       proposed_steps=n, permitted_execution_steps=execute, reference_end_s=float(ref_times[-1]),
                       joins_measured_state=True, quaternion_policy="unit-normalized, shortest-arc SLERP",
                       suffix_policy="discard executable suffix; saved template targets remain unverified plans; replan and validate from measured state")
        arrays = [p[1:],q[1:],f[1:],times[1:],ref_times[1:]]
        arrays = [np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape) for a in arrays]
        candidate = PreparedSegment(decision["decision_id"],*arrays,self.reference.dt,execute,receipt)
        self._seen_decisions.add(decision["decision_id"])
        self._latest_observation = obs
        self.actual_time_s = obs["actual_time_s"]
        self._pending = (candidate, obs)
        self._pending_reference = next_reference
        self._pending_base_version = base_version
        return candidate

    def _validate(self, positions, quaternions, fingers, intervals):
        lim = self.limits
        if not all(np.all(np.isfinite(x)) for x in (positions,quaternions,fingers)):
            raise MotionError("candidate contains non-finite numbers")
        if np.any(positions < lim.workspace_lower-1e-9) or np.any(positions > lim.workspace_upper+1e-9):
            raise MotionError("candidate or measured start is outside wrist workspace bounds")
        if (np.any(fingers < lim.finger_lower-FINGER_LIMIT_NUMERICAL_TOLERANCE_RAD) or
                np.any(fingers > lim.finger_upper+FINGER_LIMIT_NUMERICAL_TOLERANCE_RAD)):
            raise MotionError("candidate or measured start violates finger joint limits")
        linear = np.linalg.norm(np.diff(positions,axis=0),axis=1)/intervals
        angular = 2*np.arccos(np.clip(np.abs(np.sum(quaternions[:-1]*quaternions[1:],axis=1)),0,1))/intervals
        finger_speed = np.abs(np.diff(fingers,axis=0))/intervals[:,None]
        if np.any(linear > lim.wrist_speed_m_s+1e-8):
            raise MotionError(f"wrist linear speed exceeds limit: {float(linear.max()):.6g} m/s")
        if np.any(angular > lim.wrist_angular_speed_rad_s+1e-8):
            raise MotionError(f"wrist angular speed exceeds limit: {float(angular.max()):.6g} rad/s")
        if np.any(finger_speed > lim.finger_speed_rad_s+1e-8):
            raise MotionError("finger speed exceeds configured joint limits")

    def commit(self, candidate_id, executed_steps, final_observation):
        if self._pending is None or candidate_id != self._pending[0].candidate_id:
            raise MotionError("no matching pending candidate; duplicate commit rejected")
        candidate, start = self._pending
        count = _integer(executed_steps,"executed_steps")
        if count > candidate.execute_steps:
            raise MotionError("executed_steps exceeds permitted prefix")
        obs = self._observation(final_observation)
        if obs["step_id"] != start["step_id"]+count:
            raise MotionError("final observation step count disagrees with actual executed prefix")
        expected_time = start["actual_time_s"]+count*self.reference.dt
        if abs(obs["actual_time_s"]-expected_time) > 1e-6:
            raise MotionError("final physical time disagrees with actual executed prefix")
        if count and obs["observation_id"] == start["observation_id"]:
            raise MotionError("executed prefix requires a new observation_id")
        if not count and not self._same_observation(obs,start):
            raise MotionError("zero-step commit must preserve measured physical state")
        if count:
            # Persist only after actual execution; rejected/zero-step proposals
            # cannot change the working template. Every next segment is checked.
            if self._pending_reference is not self.reference:
                self.reference = self._pending_reference
                self.motion_versions.append(self.reference)
                self.motion_version_details.append(dict(version=len(self.motion_versions)-1,
                    parent=self._pending_base_version, action=candidate.receipt["action"],
                    decision_id=candidate.candidate_id, executed_steps=count,
                    unexecuted_targets_are_plans=True))
            self.reference_time_s = float(candidate.reference_times_s[count-1])
            self.candidate_time_s += count*self.reference.dt
            self.trajectory_version += 1
        self.actual_time_s = obs["actual_time_s"]
        self._latest_observation = obs
        self._pending = None
        return {**candidate.receipt, "status":"committed", "executed_steps":count,
                "discarded_suffix_steps":candidate.n_steps-count,
                "trajectory_version":self.trajectory_version,"reference_time_s":self.reference_time_s,
                "candidate_time_s":self.candidate_time_s,"actual_time_s":self.actual_time_s,
                "working_motion":self.working_motion(),
                "observation_id":obs["observation_id"], "step_id":obs["step_id"]}
