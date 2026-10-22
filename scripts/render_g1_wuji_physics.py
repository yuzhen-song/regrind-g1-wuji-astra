"""Render actual Isaac G1/Wuji states with the preserved three-view layout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from g1_wuji_physics_model import DEFAULT_OUTPUT, ROOT, workspace_path
from g1_wuji_ik import render
from check_g1_head_visibility import inspect
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--prepare_only",action="store_true")
    args = parser.parse_args()
    folder = workspace_path(args.folder)
    capture = json.loads((folder/"physics_capture.json").read_text())
    reference = workspace_path(ROOT/capture["reference"])
    if folder == reference:
        raise ValueError("Never overwrite the reference")
    states_file = folder/"isaac_physics_states.npz"
    with np.load(states_file,allow_pickle=False) as f:
        states = {k:f[k].copy() for k in f.files}
    if str(states["kind"]) != "isaac_physics":
        raise ValueError("Expected actual Isaac physics states")
    shutil.copyfile(reference/"g1_wuji_scene.xml",folder/"g1_wuji_scene.xml")
    model = mujoco.MjModel.from_xml_path(str(folder/"g1_wuji_scene.xml"))
    data = mujoco.MjData(model)
    count, dt = len(states["robot_root_state"]),float(states["dt"])
    qpos = np.tile(model.qpos0,(count,1))
    for joint,key in [("floating_base_joint","robot_root_state"),("object_free","object_root_state")]:
        start = model.joint(joint).qposadr[0]
        qpos[:,start:start+7] = states[key][:,:7]
    for i,name in enumerate(states["robot_joint_names"]):
        qpos[:,model.joint(name).qposadr[0]] = states["robot_joint_pos"][:,i]
    object_joint = list(states["object_joint_names"]).index("scissors_joint")
    qpos[:,model.joint("scissors_joint").qposadr[0]] = states["object_joint_pos"][:,object_joint]
    errors,rotation_errors = [],[]
    compared_bodies = []
    for prefix in ["robot","object"]:
        for i, name in enumerate(states[prefix+"_body_names"]):
            mapped = {"bottom":"scissors_bottom","top":"scissors_top"}.get(str(name),str(name))
            try:
                body_id = model.body(mapped).id
            except KeyError:
                continue
            compared_bodies.append(mapped)
            for frame in range(count):
                data.qpos[:] = qpos[frame]
                mujoco.mj_forward(model,data)
                errors.append(np.linalg.norm(data.xpos[body_id]-states[prefix+"_body_pos"][frame,i]))
                source_rotation = Rotation.from_quat(states[prefix+"_body_quat"][frame,i],scalar_first=True).as_matrix()
                rotation_errors.append(np.linalg.norm(Rotation.from_matrix(source_rotation @ data.xmat[body_id].reshape(3,3).T).as_rotvec()))
    if not compared_bodies or max(errors) > .002 or max(rotation_errors) > np.deg2rad(.5):
        raise RuntimeError(f"Actual Isaac and rendered model frames disagree: {max(errors,default=float('inf'))} m, {np.rad2deg(max(rotation_errors,default=float('inf')))} deg")
    pose_report = dict(samples=count,matched_bodies=compared_bodies,max_body_position_error_m=float(max(errors)),
                       max_body_orientation_error_deg=float(np.rad2deg(max(rotation_errors))))
    (folder/"render_pose_validation.json").write_text(json.dumps(pose_report,indent=2)+"\n")
    with np.load(reference/"g1_wuji_ik_states.npz",allow_pickle=False) as f:
        source = {k:f[k].copy() for k in f.files}
    poses = dict(kind="isaac_physics",dt=dt,lower_by_m=float(source["lower_by_m"]),
                 base_left_by_m=float(source["base_left_by_m"]),base_forward_by_m=float(source["base_forward_by_m"]),
                 orbit_left_deg=float(source["orbit_left_deg"]),turn_right_deg=float(source["turn_right_deg"]),
                 object_pos=states["object_root_state"][:,:3])
    np.savez_compressed(folder/"g1_wuji_physics_states.npz",qpos=qpos,dt=dt,kind="isaac_physics",
                        object_pos=poses["object_pos"],table_size_m=states["table_size_m"],table_pos_m=states["table_pos_m"])
    if args.prepare_only:
        print(json.dumps(pose_report,indent=2))
        return
    visibility = inspect(folder,diagnostics=folder)
    frames = render(model,data,qpos,poses,folder,head_camera=True)
    source_report = json.loads((reference/"report.json").read_text())
    report = dict(capture,video="g1_wuji_whole_body_physics.mp4",head_video="g1_head_rgb.mp4",frames=frames,fps=30,
                  resolution=[1280,720],video_duration_s=frames/30,
                  physics_states_sha256=hashlib.sha256(states_file.read_bytes()).hexdigest(),
                  camera_layout_matches_reference=True,head_camera=source_report["head_camera"],
                  head_visibility=visibility,render_pose_validation=pose_report)
    report["head_camera"].update(frames=frames)
    (folder/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    html = (ROOT/"scripts/g1_wuji_physics_video.html").read_text()
    html = html.replace("__REFERENCE_FOLDER__",f"../{reference.name}")
    html = html.replace("__MAX_RISE_CM__",f"{capture['object_max_rise_m']*100:.2f}")
    html = html.replace("__VISIBLE_COUNT__",str(visibility["visible_frames"]))
    html = html.replace("__SAMPLE_COUNT__",str(count))
    (folder/"index.html").write_text(html)
    print(json.dumps(dict(frames=frames,object_max_rise_cm=capture["object_max_rise_m"]*100,
                         head_visible_samples=visibility["visible_frames"],pose_validation=pose_report),indent=2))


if __name__ == "__main__":
    main()
