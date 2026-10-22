"""Observe an existing physical capture using CPU NumPy only; never replay it.

The returned snapshots contain measured states for offline rendering. Targets
appear only as separately labelled diagnostic evidence in the packet.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STATE_FIELDS = (
    "robot_root_state", "robot_joint_pos", "robot_joint_vel", "robot_body_pos", "robot_body_quat",
    "object_root_state", "object_joint_pos", "object_joint_vel", "object_body_pos", "object_body_quat",
)
NAME_FIELDS = ("robot_joint_names", "robot_body_names", "object_joint_names", "object_body_names")


class BaselineError(ValueError):
    pass


def observation_schema():
    def obj(properties):
        return {"type":"object", "properties":properties, "required":list(properties), "additionalProperties":False}
    string = {"type":"string"}
    strings = {"type":"array", "items":string}
    return obj({
        "segments":{"type":"array", "items":obj({"start_s":{"type":"number"},"end_s":{"type":"number"},
                     "intent":string,"evidence":strings})},
        "failure_hypotheses":{"type":"array", "items":obj({"cause":string,"evidence":strings,
                              "confidence":{"type":"string","enum":["low","medium","high"]}})},
        "suggested_focus":strings,
        "memory_notes":strings,
    })


def _names(values, label):
    result = [x.decode("utf-8") if isinstance(x,bytes) else str(x) for x in np.asarray(values).tolist()]
    if len(set(result)) != len(result) or any(not x for x in result):
        raise BaselineError(f"{label}: names must be non-empty and unique")
    return result


def _numeric(value, shape, label):
    arr = np.asarray(value, dtype=float)
    if arr.shape != shape or not np.all(np.isfinite(arr)):
        raise BaselineError(f"{label}: expected finite shape {shape}, got {arr.shape}")
    return arr


def _angle_error(a, b):
    an = np.linalg.norm(a,axis=1)
    bn = np.linalg.norm(b,axis=1)
    if np.any(np.abs(an-1)>1e-3) or np.any(np.abs(bn-1)>1e-3):
        raise BaselineError("wrist quaternions must be unit quaternions")
    dot = np.sum((a/an[:,None])*(b/bn[:,None]),axis=1)
    return 2*np.arccos(np.clip(np.abs(dot),0,1))


def _analyze_arrays(reference, physics):
    """Pure analysis entry for synthetic tests; files are validated by load_baseline."""
    if str(np.asarray(physics["kind"]).item()) != "isaac_physics":
        raise BaselineError("baseline must be an actual Isaac physics capture")
    times = np.asarray(physics["timestamps_s"],dtype=float)
    if times.ndim != 1 or len(times)<2 or not np.all(np.isfinite(times)) or np.any(np.diff(times)<=0):
        raise BaselineError("timestamps must be finite and strictly increasing")
    n = len(times)
    dt = float(np.asarray(reference["dt"]).item())
    if not np.isfinite(dt) or dt<=0 or not np.allclose(np.diff(times),dt,rtol=0,atol=1e-8) or abs(times[0])>1e-8:
        raise BaselineError("capture sampling must align with reference dt and start at zero")
    if abs(float(np.asarray(physics["dt"]).item())-dt)>1e-10:
        raise BaselineError("physics/reference dt mismatch")
    names = {key:_names(physics[key],key) for key in NAME_FIELDS}
    rj, rb, oj, ob = (len(names[key]) for key in NAME_FIELDS)
    shapes = ((n,13),(n,rj),(n,rj),(n,rb,3),(n,rb,4),(n,13),(n,oj),(n,oj),(n,ob,3),(n,ob,4))
    actual = {key:_numeric(physics[key],shape,key) for key,shape in zip(STATE_FIELDS,shapes)}
    if "root" not in names["robot_body_names"]:
        raise BaselineError("missing measured Wuji wrist body 'root'; cannot substitute another frame")
    finger_names = _names(reference["finger_joint_names"],"reference finger names")
    g1_names = _names(reference["g1_joint_names"],"reference G1 names")
    if len(finger_names)!=20 or set(g1_names+finger_names)!=set(names["robot_joint_names"]):
        raise BaselineError("reference and measured joint names do not match")
    nr = len(reference["wrist_target_pos"])
    if nr<n:
        raise BaselineError("physics capture is longer than its reference")
    target_p = _numeric(reference["wrist_target_pos"],(nr,3),"reference wrist")[:n]
    target_q = _numeric(reference["wrist_target_quat"],(nr,4),"reference rotation")[:n]
    target_g = _numeric(reference["g1_joint_positions"],(nr,len(g1_names)),"reference G1 joints")[:n]
    target_f = _numeric(reference["finger_joint_positions"],(nr,20),"reference fingers")[:n]
    reference_joint_names = g1_names+finger_names
    order = [reference_joint_names.index(name) for name in names["robot_joint_names"]]
    targets = np.c_[target_g,target_f][:,order]
    commanded = _numeric(physics["commanded_joint_positions"],(n,rj),"captured commanded joints")
    if not np.allclose(commanded,targets,rtol=0,atol=1e-8):
        raise BaselineError("captured commanded joints differ from the supplied reference")
    wrist_id = names["robot_body_names"].index("root")
    finger_ids = [names["robot_joint_names"].index(name) for name in finger_names]
    wrist = actual["robot_body_pos"][:,wrist_id]
    wrist_q = actual["robot_body_quat"][:,wrist_id]
    object_p = actual["object_root_state"][:,:3]
    distance = np.linalg.norm(wrist-object_p,axis=1)
    finger_speed = np.linalg.norm(actual["robot_joint_vel"][:,finger_ids],axis=1)
    wrist_error = np.linalg.norm(wrist-target_p,axis=1)
    rotation_error = _angle_error(wrist_q,target_q)
    errors = np.abs(actual["robot_joint_pos"]-commanded)
    peak_frame, peak_joint = np.unravel_index(int(np.argmax(errors)),errors.shape)
    joint_peak_frames = np.argmax(errors,axis=0)
    by_joint = [{"joint_name":name,"max_abs_error_rad":float(errors[joint_peak_frames[j],j]),
                 "time_s":float(times[joint_peak_frames[j]])} for j,name in enumerate(names["robot_joint_names"])]
    by_joint.sort(key=lambda item:item["max_abs_error_rad"],reverse=True)
    frame_events = {}
    for name,index in (("start",0),("closest_wrist_to_object",int(np.argmin(distance))),
                       ("peak_measured_finger_speed",int(np.argmax(finger_speed))),
                       ("peak_wrist_position_tracking_error",int(np.argmax(wrist_error))),("end",n-1)):
        frame_events.setdefault(index,[]).append(name)
    indices = sorted(frame_events)
    snapshots, events = [], []
    for index in indices:
        snapshots.append({**{key:arr[index].tolist() for key,arr in actual.items()},**names,
                          "time_s":float(times[index]),"frame_index":index,"events":frame_events[index]})
        events.append({"frame_index":index,"time_s":float(times[index]),"events":frame_events[index],
            "measured_wrist_position_world_m":wrist[index].tolist(),
            "measured_wrist_quaternion_wxyz":wrist_q[index].tolist(),
            "target_wrist_position_world_m":target_p[index].tolist(),
            "target_wrist_quaternion_wxyz":target_q[index].tolist(),
            "measured_finger_positions_rad":actual["robot_joint_pos"][index,finger_ids].tolist(),
            "target_finger_positions_rad":target_f[index].tolist(),
            "measured_object_root_pose_world_wxyz":actual["object_root_state"][index,:7].tolist(),
            "measured_object_joint_positions_rad":actual["object_joint_pos"][index].tolist(),
            "wrist_to_object_root_distance_m":float(distance[index]),
            "wrist_position_error_m":float(wrist_error[index]),
            "wrist_rotation_error_rad":float(rotation_error[index]),
            "measured_finger_speed_l2_rad_s":float(finger_speed[index])})
    rise = object_p[:,2]-object_p[0,2]
    segments = []
    for start,end in zip(indices[:-1],indices[1:]):
        target_rise = float(target_p[end,2]-target_p[start,2])
        distance_change = float(distance[end]-distance[start])
        object_rise = float(object_p[end,2]-object_p[start,2])
        speed = float(finger_speed[start:end+1].max())
        if target_rise>.01 and float(rise[start:end+1].max())<.005:
            intent = "possible_lift_attempt_without_observed_object_lift"
        elif distance_change<-.005:
            intent = "possible_approach"
        elif float(distance[start:end+1].min())<=float(distance.min())+.02 and speed>.01:
            intent = "possible_hand_object_interaction"
        else:
            intent = "possible_reposition_or_hold"
        segments.append({"start_s":float(times[start]),"end_s":float(times[end]),"intent_hypothesis":intent,
                         "is_hypothesis":True,"evidence":{
                             "measured_wrist_object_distance_change_m":distance_change,
                             "target_wrist_vertical_change_m":target_rise,
                             "measured_object_root_vertical_change_m":object_rise,
                             "measured_peak_finger_speed_l2_rad_s":speed}})
    packet = {
        "mode":"observe_only", "actions_allowed":False, "source_kind":"actual_physics_capture",
        "samples":n,"duration_s":float(times[-1]-times[0]),"dt_s":dt,
        "wrist_frame":"Wuji root body, world frame; matches reference wrist target",
        "finger_names":finger_names,"object_joint_names":names["object_joint_names"],
        "selected_events":events,"preliminary_segment_hypotheses":segments,
        "tracking":{
            "max_joint_error":{"joint_name":names["robot_joint_names"][peak_joint],
                 "time_s":float(times[peak_frame]),"frame_index":int(peak_frame),
                 "abs_error_rad":float(errors[peak_frame,peak_joint]),
                 "commanded_rad":float(commanded[peak_frame,peak_joint]),
                 "measured_rad":float(actual["robot_joint_pos"][peak_frame,peak_joint])},
            "joint_max_errors_by_name":by_joint,
            "max_wrist_position_error_m":float(wrist_error.max()),
            "max_wrist_rotation_error_rad":float(rotation_error.max()),
            "minimum_wrist_to_object_root_distance_m":float(distance.min())},
        "physical_outcome":{
            "object_max_root_rise_m":float(rise.max()),"object_final_displacement_m":(object_p[-1]-object_p[0]).tolist(),
            "object_joint_min_rad":actual["object_joint_pos"].min(axis=0).tolist(),
            "object_joint_max_rad":actual["object_joint_pos"].max(axis=0).tolist(),
            "grasp_success_verified":False,"two_snips_verified":False,
            "interpretation":"No positive object root rise was observed; lifting was not achieved."
                if float(rise.max())<=1e-6 else
                "Root rise alone does not establish full clearance, ring insertion, retained grasp, or two snips."},
        "interpretation_limits":[
            "Segment intents are hypotheses inferred from motion, not task labels or contact verification.",
            "Wrist-to-object-root proximity is not fingertip contact or proof of ring insertion.",
            "Targets are diagnostic references; all rendering snapshots are measured physical states.",
            "No force/contact record is available in this capture; failure causes require multimodal inspection.",
        ],
    }
    return {"packet":packet,"snapshots":snapshots}


def _inside(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT/path
    path = path.resolve(strict=True)
    if not path.is_relative_to(ROOT):
        raise BaselineError("baseline paths must stay inside REGRIND")
    return path


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def load_baseline(reference_dir, physics_dir):
    """Read exactly the named reference NPZ, actual NPZ, and capture report."""
    reference_dir, physics_dir = _inside(reference_dir),_inside(physics_dir)
    reference_path = _inside(reference_dir/"g1_wuji_ik_states.npz")
    physics_path = _inside(physics_dir/"isaac_physics_states.npz")
    report_path = _inside(physics_dir/"physics_capture.json")
    report = json.loads(report_path.read_text())
    if report.get("status")!="complete" or report.get("physics_simulated") is not True:
        raise BaselineError("baseline report is not a completed physical execution")
    reference_hash, physics_hash = _sha256(reference_path),_sha256(physics_path)
    expected_hash = report.get("reference_states_sha256")
    if expected_hash is not None and expected_hash!=reference_hash:
        raise BaselineError("reference SHA-256 differs from the physical capture report")
    if report.get("reference") is not None and _inside(report["reference"])!=reference_dir:
        raise BaselineError("capture report references a different trajectory directory")
    with np.load(reference_path,allow_pickle=False) as data:
        reference = {key:data[key].copy() for key in ("dt","wrist_target_pos","wrist_target_quat",
                     "g1_joint_names","g1_joint_positions","finger_joint_names","finger_joint_positions")}
    with np.load(physics_path,allow_pickle=False) as data:
        physics = {key:data[key].copy() for key in (*STATE_FIELDS,*NAME_FIELDS,
                   "kind","dt","timestamps_s","commanded_joint_positions")}
    result = _analyze_arrays(reference,physics)
    result["packet"]["provenance"] = {
        "reference_path":str(reference_path.relative_to(ROOT)),"physics_path":str(physics_path.relative_to(ROOT)),
        "reference_sha256":reference_hash,"physics_sha256":physics_hash,
        "capture_report_reference_hash_verified":expected_hash is not None,
        "commanded_joint_reference_match_verified":True,
        "pelvis_support":report.get("pelvis_support"),
        "object_state_overwrites_after_initialization":report.get("object_state_overwrites_after_initialization"),
        "robot_joint_state_overwrites_after_initialization":report.get("robot_joint_state_overwrites_after_initialization"),
    }
    return result
