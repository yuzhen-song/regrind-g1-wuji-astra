"""G1 + mounted Wuji right hand: whole-body IK replay, without dynamics or RL.

The original hand/object H5 trajectory and tabletop are inputs, never modified.
Floating pelvis + all 29 G1 joints solve wrist, fixed-foot and COM objectives.
The 20 Wuji finger joints are copied exactly from the reference at 120 Hz.
"""

from __future__ import annotations

import argparse
import copy
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

from render_wuji_video import ROOT, JOINT_NAMES, local_path, load_poses, make_model
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

G1_DIR = ROOT / "vendor/unitree_mujoco/unitree_robots/g1"
INPUT = ROOT / "data/retargeted_traj/wujihand/scissors/retargeted_120fps.h5"
# The existing folder was named by the user; preserve it and all prior files.
OUTPUT = ROOT / "outputs/visualization/small_tabel/g1_wuji"
HEAD_CAMERA_CONFIG = ROOT / "configs/g1_head_camera.json"


def lowered_poses(poses: dict, distance: float) -> dict:
    """Translate the complete manipulation scene without editing its inputs."""
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("--lower_by must be a finite, nonnegative distance in metres")
    result = copy.deepcopy(poses)
    for key in ("robot_pos", "object_pos"):
        result[key][:, 2] -= distance
    result["table_pos_m"][2] -= distance
    result["lower_by_m"] = distance
    return result


def orbit_stance_left(base_xy, base_yaw, pivot_xy, degrees):
    """Move a stance around a fixed pivot toward the robot's current left."""
    if not np.isfinite(degrees) or degrees < 0:
        raise ValueError("--orbit_left_deg must be a finite, nonnegative angle")
    radius = np.asarray(base_xy) - np.asarray(pivot_xy)
    if not degrees:
        return np.asarray(base_xy).copy(), base_yaw, 0.
    left = np.array([-np.sin(base_yaw), np.cos(base_yaw)])
    tangent_left = float(np.array([-radius[1], radius[0]]) @ left)
    if abs(tangent_left) < 1e-10:
        raise ValueError("The orbit tangent has no clear robot-left direction for this stance and pivot")
    # For a robot facing a pivot in front of it, moving left around the pivot
    # is clockwise from above. Choose by the tangent instead of assuming +yaw.
    angle = np.copysign(np.deg2rad(degrees), tangent_left)
    rotation = Rotation.from_euler("z", angle).as_matrix()[:2, :2]
    return np.asarray(pivot_xy) + rotation @ radius, base_yaw + angle, angle


def build_scene(poses: dict, output: Path, head_camera=False) -> tuple[mujoco.MjModel, list[str]]:
    hand_scene = make_model(poses["object_scale"], 1280, 720, poses["table_size_m"], poses["table_pos_m"])
    component = output / "hand_scene.xml"
    mujoco.mj_saveLastXML(str(component), hand_scene)
    scene = ET.parse(component).getroot()
    scene.set("model", "G1_Wuji_whole_body_IK")
    world, assets = scene.find("worldbody"), scene.find("asset")
    hand = world.find("body[@name='root']")
    world.remove(hand)
    for joint in list(hand):
        if joint.tag in ("joint", "freejoint"):
            hand.remove(joint)
    # Wuji palm extends along -X of its original root. Flip about Z so that
    # the mounted palm extends along +X of G1's distal wrist flange.
    hand.set("pos", "0.035 0 0")
    hand.set("quat", "0 0 0 1")
    ET.SubElement(hand, "site", name="wuji_wrist_target", pos="0 0 0", size="0.002", group="5")
    ET.SubElement(hand, "geom", name="wrist_adapter", type="cylinder", size="0.020 0.0175",
                  pos="0.0175 0 0", quat="0.70710678 0 0.70710678 0", rgba="0.12 0.14 0.17 1",
                  contype="0", conaffinity="0")
    g1 = ET.parse(G1_DIR / "g1_29dof.xml").getroot()
    joint_names = [j.get("name") for j in g1.find("worldbody").iter("joint") if j.get("type") != "free"]
    for child in g1.find("default"):
        scene.find("default").append(copy.deepcopy(child))
    for mesh in g1.find("asset"):
        mesh = copy.deepcopy(mesh)
        mesh.set("file", str(G1_DIR / "meshes" / mesh.get("file")))
        assets.append(mesh)
    pelvis = copy.deepcopy(g1.find("worldbody/body[@name='pelvis']"))
    for body in pelvis.iter("body"):
        for geom in list(body):
            if geom.tag == "geom":
                if geom.get("group") != "1" or geom.get("mesh") == "right_rubber_hand":
                    body.remove(geom)
                else:
                    geom.set("contype", "0")
                    geom.set("conaffinity", "0")
    wrist = pelvis.find(".//body[@name='right_wrist_yaw_link']")
    wrist.append(hand)
    if head_camera:
        config = json.loads(HEAD_CAMERA_CONFIG.read_text())
        torso = pelvis.find(f".//body[@name='{config['parent_body']}']")
        # URDF sensor frame: +X forward, +Y left, +Z up. MuJoCo camera:
        # +X image-right, +Y image-up, -Z optical-forward.
        optical_axes = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
        mount_rotation = Rotation.from_euler("xyz", config["mount_rpy_rad"]).as_matrix()
        camera_quat = Rotation.from_matrix(mount_rotation @ optical_axes).as_quat(scalar_first=True)
        ET.SubElement(torso, "camera", name=config["name"], mode="fixed",
                      pos=" ".join(map(str, config["position_m"])),
                      quat=" ".join(map(str, camera_quat)), fovy=str(config["vertical_fov_deg"]))
    for side in ("left", "right"):
        ankle = pelvis.find(f".//body[@name='{side}_ankle_roll_link']")
        ET.SubElement(ankle, "site", name=f"{side}_sole", pos="0.035 0 -0.035", size="0.002", group="5")
    world.insert(0, pelvis)
    ET.SubElement(world, "geom", name="g1_floor", type="plane", size="3 3 0.02", pos="0 0 0",
                  rgba="0.12 0.15 0.19 1", contype="0", conaffinity="0")
    for tag in ("actuator", "sensor", "keyframe"):
        element = scene.find(tag)
        if element is not None:
            scene.remove(element)
    compiler = scene.find("compiler")
    compiler.attrib.pop("meshdir", None)
    compiler.set("balanceinertia", "true")
    target = output / "g1_wuji_scene.xml"
    ET.indent(scene)
    target.write_bytes(ET.tostring(scene, encoding="utf-8", xml_declaration=True))
    return mujoco.MjModel.from_xml_path(str(target)), joint_names


def forward(model, data):
    mujoco.mj_forward(model, data)


def rotation_error(target, current):
    return Rotation.from_matrix(target @ current.T).as_rotvec()


class WholeBodyIK:
    def __init__(self, model, data, names, base_xy=(-0.25, 0.20), base_yaw=-0.55):
        self.m, self.d, self.names = model, data, names
        self.joint_q = np.array([model.joint(n).qposadr[0] for n in names])
        self.joint_v = np.array([model.joint(n).dofadr[0] for n in names])
        self.base_q = model.joint("floating_base_joint").qposadr[0]
        base_v = model.joint("floating_base_joint").dofadr[0]
        self.variables = np.r_[np.arange(base_v, base_v + 6), self.joint_v]
        self.finger_q = np.array([model.joint(n).qposadr[0] for n in JOINT_NAMES])
        self.pelvis = model.body("pelvis").id
        self.hand = model.body("root").id
        self.feet = [model.site(f"{side}_sole").id for side in ("left", "right")]
        self.limits = np.array([model.jnt_range[model.joint(n).id] for n in names])
        data.qpos[self.base_q:self.base_q + 3] = [*base_xy, 0.79]
        base_rotation = Rotation.from_euler("z", base_yaw)
        data.qpos[self.base_q + 3:self.base_q + 7] = base_rotation.as_quat(scalar_first=True)
        seeds = {
            "left_hip_pitch_joint": -.08, "right_hip_pitch_joint": -.08,
            "left_knee_joint": .16, "right_knee_joint": .16,
            "left_ankle_pitch_joint": -.08, "right_ankle_pitch_joint": -.08,
            "left_shoulder_roll_joint": .12, "left_elbow_joint": .5,
            "right_shoulder_pitch_joint": -.8, "right_shoulder_roll_joint": -.15,
            "right_elbow_joint": .8, "right_wrist_roll_joint": -.6,
        }
        for name, value in seeds.items():
            data.qpos[model.joint(name).qposadr[0]] = value
        forward(model, data)
        data.qpos[self.base_q + 2] -= np.mean(data.site_xpos[self.feet, 2])
        forward(model, data)
        self.foot_pos = data.site_xpos[self.feet].copy()
        self.foot_rot = data.site_xmat[self.feet].reshape(2, 3, 3).copy()
        self.com_target = np.mean(self.foot_pos[:, :2], axis=0)
        self.base_nominal = data.qpos[self.base_q:self.base_q + 3].copy()
        self.base_rotation = base_rotation.as_matrix()
        self.posture = data.qpos[self.joint_q].copy()
        self.posture_weights = np.array([.10 if "waist" in n else .12 if "right_" in n and
                                        any(s in n for s in ("shoulder", "wrist", "elbow")) else .3 for n in names])
        self.jp, self.jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.jcom = np.zeros((3, model.nv))

    def set_reference(self, poses, i):
        self.d.qpos[self.finger_q] = poses["robot_joints"][i]
        object_q = self.m.joint("object_free").qposadr[0]
        self.d.qpos[object_q:object_q + 3] = poses["object_pos"][i]
        self.d.qpos[object_q + 3:object_q + 7] = poses["object_quat"][i]
        self.d.qpos[self.m.joint("scissors_joint").qposadr[0]] = poses["object_joint"][i]

    def system(self, target_pos, target_rot):
        blocks, errors = [], []
        def add(jac, error, weight):
            blocks.append(jac[:, self.variables] * np.asarray(weight).reshape(-1, 1))
            errors.append(error * weight)
        # Strong fixed-foot objectives: legs and floating pelvis can participate
        # while both foot poses remain at their initial ground locations.
        for index, site in enumerate(self.feet):
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, site)
            add(self.jp, self.foot_pos[index] - self.d.site_xpos[site], 300.)
            add(self.jr, rotation_error(self.foot_rot[index], self.d.site_xmat[site].reshape(3, 3)), 100.)
        mujoco.mj_jacBody(self.m, self.d, self.jp, self.jr, self.hand)
        add(self.jp, target_pos - self.d.xpos[self.hand], 100.)
        add(self.jr, rotation_error(target_rot, self.d.xmat[self.hand].reshape(3, 3)), 35.)
        mujoco.mj_jacSubtreeCom(self.m, self.d, self.jcom, self.pelvis)
        add(self.jcom[:2], self.com_target - self.d.subtree_com[self.pelvis, :2], 30.)
        mujoco.mj_jacBody(self.m, self.d, self.jp, self.jr, self.pelvis)
        add(self.jr, rotation_error(self.base_rotation, self.d.xmat[self.pelvis].reshape(3, 3)), np.array([3., 3., .7]))
        add(self.jp, self.base_nominal - self.d.xpos[self.pelvis], .8)
        posture_jac = np.zeros((len(self.names), self.m.nv))
        posture_jac[np.arange(len(self.names)), self.joint_v] = 1
        add(posture_jac, self.posture - self.d.qpos[self.joint_q], self.posture_weights)
        return np.vstack(blocks), np.concatenate(errors)

    def measure(self, target_pos, target_rot):
        return {
            "wrist_position_m": float(np.linalg.norm(self.d.xpos[self.hand] - target_pos)),
            "wrist_rotation_rad": float(np.linalg.norm(rotation_error(target_rot, self.d.xmat[self.hand].reshape(3, 3)))),
            "foot_position_m": float(np.max(np.linalg.norm(self.d.site_xpos[self.feet] - self.foot_pos, axis=1))),
            "foot_rotation_rad": float(max(np.linalg.norm(rotation_error(r, self.d.site_xmat[s].reshape(3, 3)))
                                               for r, s in zip(self.foot_rot, self.feet))),
            "com_xy_m": float(np.linalg.norm(self.d.subtree_com[self.pelvis, :2] - self.com_target)),
        }

    def solve(self, poses, i, max_iterations=80):
        self.set_reference(poses, i)
        target_pos = poses["robot_pos"][i]
        target_rot = Rotation.from_quat(poses["robot_quat"][i], scalar_first=True).as_matrix()
        forward(self.m, self.d)
        for iteration in range(max_iterations):
            matrix, error = self.system(target_pos, target_rot)
            hessian = matrix.T @ matrix + np.eye(len(self.variables)) * .015
            delta = np.linalg.solve(hessian, matrix.T @ error)
            delta *= min(1., .12 / max(np.abs(delta).max(), 1e-12))
            velocity = np.zeros(self.m.nv)
            velocity[self.variables] = delta
            mujoco.mj_integratePos(self.m, self.d.qpos, velocity, 1.)
            self.d.qpos[self.joint_q] = np.clip(self.d.qpos[self.joint_q], self.limits[:, 0], self.limits[:, 1])
            forward(self.m, self.d)
            if np.max(np.abs(delta)) < 1e-6:
                break
        self.d.time = i * poses["dt"]
        return self.measure(target_pos, target_rot)


def solve_trajectory(model, data, names, poses, output, base_xy, base_yaw):
    solver = WholeBodyIK(model, data, names, base_xy, base_yaw)
    frames, metrics = [], []
    start = time.monotonic()
    for i in range(len(poses["robot_pos"])):
        metrics.append(solver.solve(poses, i, max_iterations=250 if i == 0 else 60))
        frames.append(data.qpos.copy())
        if i % 60 == 0:
            m = metrics[-1]
            print(f"IK {i}/{len(poses['robot_pos'])}: wrist {m['wrist_position_m']*1000:.3f} mm, "
                  f"orientation {np.degrees(m['wrist_rotation_rad']):.3f} deg, feet {m['foot_position_m']*1000:.3f} mm", flush=True)
    arrays = {key: np.array([m[key] for m in metrics]) for key in metrics[0]}
    result = np.stack(frames)
    np.savez_compressed(output / "g1_wuji_ik_states.npz", qpos=result, dt=poses["dt"],
                        g1_joint_names=np.asarray(names), g1_joint_positions=result[:, solver.joint_q],
                        finger_joint_names=np.asarray(JOINT_NAMES), finger_joint_positions=result[:, solver.finger_q],
                        foot_target_pos=solver.foot_pos, foot_target_rot=solver.foot_rot,
                        com_target_xy=solver.com_target, table_size_m=poses["table_size_m"],
                        table_pos_m=poses["table_pos_m"], lower_by_m=poses["lower_by_m"],
                        base_xy_m=np.asarray(base_xy), base_yaw_rad=base_yaw,
                        base_left_by_m=poses.get("base_left_by_m", 0.),
                        base_forward_by_m=poses.get("base_forward_by_m", 0.),
                        turn_right_deg=poses.get("turn_right_deg", 0.),
                        turn_center_xy_m=poses.get("turn_center_xy_m", solver.com_target),
                        orbit_left_deg=poses.get("orbit_left_deg", 0.),
                        orbit_yaw_delta_rad=poses.get("orbit_yaw_delta_rad", 0.),
                        orbit_center_xy_m=poses.get("orbit_center_xy_m", poses["object_pos"][0, :2]),
                        wrist_target_pos=poses["robot_pos"], wrist_target_quat=poses["robot_quat"],
                        object_target_pos=poses["object_pos"], object_target_quat=poses["object_quat"],
                        object_target_joint=poses["object_joint"], **arrays)
    stats = {key: {"max": float(a.max()), "mean": float(a.mean())} for key, a in arrays.items()}
    stats["solve_seconds"] = time.monotonic() - start
    stats["finger_joint_max_error_rad"] = float(np.max(np.abs(result[:, solver.finger_q] - poses["robot_joints"])))
    stats["g1_joint_range_motion_rad"] = dict(zip(names, np.ptp(result[:, solver.joint_q], axis=0).tolist()))
    (output / "ik_diagnostics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)
    return result, stats


def render(model, data, qpos, poses, output, fps=30, head_camera=False):
    font_path = Path(imageio.__file__).parents[1] / "matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"
    font = ImageFont.truetype(str(font_path), 21)
    small_font = ImageFont.truetype(str(font_path), 18)
    indices = np.rint(np.arange(0, (len(qpos) - 1) * poses["dt"] + 1e-8, 1 / fps) / poses["dt"]).astype(int)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (-.08, .03, .76)
    camera.distance, camera.azimuth, camera.elevation = 2.6, -135, -13
    detail = mujoco.MjvCamera()
    detail.lookat[:] = (.03, -.08, 1.05 - poses["lower_by_m"])
    detail.distance, detail.azimuth, detail.elevation = .75, 135, -30
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    snapshots = []
    head_snapshots, head_positions, head_rotations = [], [], []
    head_camera_id = model.camera("g1_head_rgb").id if head_camera else None
    peak = int(np.argmax(poses["object_pos"][:, 2]))
    selected = {0, int(indices[np.argmin(abs(indices - peak))]), int(indices[-1])}
    is_physics = poses.get("kind") == "isaac_physics"
    video = output / ("g1_wuji_whole_body_physics.mp4" if is_physics else "g1_wuji_whole_body_ik.mp4")
    with mujoco.Renderer(model, height=720, width=1280) as renderer, ExitStack() as writers:
        writer_options = dict(fps=fps, codec="libx264", quality=8, macro_block_size=1,
                              ffmpeg_params=["-movflags", "+faststart"])
        writer = writers.enter_context(imageio.get_writer(video, **writer_options))
        head_writer = (writers.enter_context(imageio.get_writer(output / "g1_head_rgb.mp4", **writer_options))
                       if head_camera else None)
        for index in indices:
            data.qpos[:] = qpos[index]
            data.time = index * poses["dt"]
            forward(model, data)
            renderer.update_scene(data, camera=camera, scene_option=options)
            frame = Image.fromarray(renderer.render())
            renderer.update_scene(data, camera=detail, scene_option=options)
            inset = Image.fromarray(renderer.render()).resize((384, 216), Image.Resampling.LANCZOS)
            frame.paste(inset, (878, 484))
            if head_camera:
                renderer.update_scene(data, camera="g1_head_rgb", scene_option=options)
                head_frame = Image.fromarray(renderer.render())
                frame.paste(head_frame.resize((384, 216), Image.Resampling.LANCZOS), (878, 118))
                head_writer.append_data(np.asarray(head_frame))
                head_positions.append(data.cam_xpos[head_camera_id].copy())
                head_rotations.append(data.cam_xmat[head_camera_id].reshape(3, 3).copy())
                if index == 0:
                    head_frame.save(output / "head_camera_preview.png")
                if index in selected:
                    head_snapshots.append(head_frame.copy())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 1280, 76), fill=(18, 24, 31))
            title = ("G1 + WujiHand | Isaac physics | Supported pelvis / PD replay | No RL" if is_physics else
                     "G1 + WujiHand | Whole-body IK replay | No dynamics / no RL")
            draw.text((18, 10), title, font=font, fill=(240, 242, 247))
            label = (f"Original trajectory shifted down {poses['lower_by_m'] * 100:g} cm"
                     if poses["lower_by_m"] else "Original hand + object trajectory")
            if poses.get("base_left_by_m", 0.):
                label = (f"Scene down {poses['lower_by_m'] * 100:g} cm | "
                         f"G1 left {poses['base_left_by_m'] * 100:g} cm")
            if poses.get("orbit_left_deg", 0.):
                label = (f"Scene down {poses['lower_by_m'] * 100:g} cm | "
                         f"G1 orbit left {poses['orbit_left_deg']:g} deg")
            if poses.get("base_forward_by_m", 0.):
                label += f" | Forward {poses['base_forward_by_m'] * 100:g} cm"
            if poses.get("turn_right_deg", 0.):
                label = (f"Scene down {poses['lower_by_m'] * 100:g} cm | Forward "
                         f"{poses.get('base_forward_by_m', 0.) * 100:g} cm | "
                         f"G1 turn right {poses['turn_right_deg']:g} deg")
            draw.text((18, 42), f"{label}    t = {index * poses['dt']:.2f} s    table = 35 x 35 cm", font=font, fill=(176, 209, 233))
            if head_camera:
                for rectangle, position, title in (
                    ((876, 88, 1264, 116), (886, 92), "G1 head RGB (simulation)"),
                    ((876, 454, 1264, 482), (886, 458), "Hand close-up"),
                ):
                    draw.rectangle(rectangle, fill=(18, 24, 31))
                    draw.text(position, title, font=small_font, fill=(176, 209, 233))
                draw.rectangle((876, 116, 1264, 336), outline=(176, 209, 233), width=2)
            draw.rectangle((876, 482, 1264, 702), outline=(176, 209, 233), width=2)
            writer.append_data(np.asarray(frame))
            if index == 0:
                frame.save(output / "preview.png")
            if index in selected:
                snapshots.append(frame.copy())
    sheet = Image.new("RGB", (1280 * len(snapshots), 720))
    for i, frame in enumerate(snapshots):
        sheet.paste(frame, (i * 1280, 0))
    sheet.save(output / "keyframes.jpg", quality=90)
    if head_camera:
        head_sheet = Image.new("RGB", (640 * len(head_snapshots), 360))
        for i, snapshot in enumerate(head_snapshots):
            head_sheet.paste(snapshot.resize((640, 360), Image.Resampling.LANCZOS), (640 * i, 0))
        head_sheet.save(output / "head_camera_keyframes.jpg", quality=90)
        np.savez_compressed(output / "head_camera_states.npz", frame_indices=indices,
                            timestamps_s=indices * poses["dt"], position_world_m=np.asarray(head_positions),
                            rotation_world=np.asarray(head_rotations))
        (output / "head_camera_config.json").write_text(HEAD_CAMERA_CONFIG.read_text())
    return len(indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Output folder; lowered scenes default to a separate variant folder")
    parser.add_argument("--lower_by", type=float, default=0., help="Lower table, wrist and object together by this distance in metres")
    parser.add_argument("--base_xy", type=float, nargs=2, default=(-.25, .20))
    parser.add_argument("--base_yaw", type=float, default=-.55)
    parser.add_argument("--base_left_by", type=float, default=0.,
                        help="Move G1 along its nominal local +Y (left) direction, in metres; keep the scene fixed in x/y")
    parser.add_argument("--orbit_left_deg", type=float, default=0.,
                        help="Orbit G1 stance toward its current left around the initial scissors position; rotate heading with feet")
    parser.add_argument("--base_forward_by", type=float, default=0.,
                        help="Move G1 along its local +X after the orbit rotation, in metres")
    parser.add_argument("--turn_right_deg", type=float, default=0.,
                        help="Turn the stance right about the fixed midpoint between the feet, after forward translation")
    parser.add_argument("--head_camera", action="store_true", help="Add synchronized, torso-mounted G1 head RGB view and a separate RGB video")
    parser.add_argument("--solve_only", action="store_true")
    parser.add_argument("--render_saved", action="store_true")
    args = parser.parse_args()
    poses = lowered_poses(load_poses(INPUT), args.lower_by)
    if not np.isfinite(args.base_left_by) or args.base_left_by < 0:
        raise ValueError("--base_left_by must be a finite, nonnegative distance in metres")
    poses["base_left_by_m"] = args.base_left_by
    # Unitree's local +Y is left. Rotate that vector by the nominal stance yaw;
    # do not confuse robot-left with world +X/+Y or the camera's screen-left.
    base_shift = Rotation.from_euler("z", args.base_yaw).apply([0., args.base_left_by, 0.])
    base_before_orbit = np.asarray(args.base_xy) + base_shift[:2]
    orbit_center = poses["object_pos"][0, :2].copy()
    base_xy, base_yaw, orbit_angle = orbit_stance_left(base_before_orbit, args.base_yaw,
                                                     orbit_center, args.orbit_left_deg)
    poses.update(orbit_left_deg=args.orbit_left_deg, orbit_yaw_delta_rad=orbit_angle,
                 orbit_center_xy_m=orbit_center)
    if not np.isfinite(args.base_forward_by) or args.base_forward_by < 0:
        raise ValueError("--base_forward_by must be a finite, nonnegative distance in metres")
    base_before_forward = base_xy.copy()
    forward_shift = Rotation.from_euler("z", base_yaw).apply([args.base_forward_by, 0., 0.])
    base_xy += forward_shift[:2]
    poses["base_forward_by_m"] = args.base_forward_by
    if not np.isfinite(args.turn_right_deg) or args.turn_right_deg < 0:
        raise ValueError("--turn_right_deg must be a finite, nonnegative angle")
    poses["turn_right_deg"] = args.turn_right_deg
    base_before_turn, yaw_before_turn = base_xy.copy(), base_yaw
    variant = OUTPUT.name
    if args.lower_by:
        variant += f"_lowered_{args.lower_by * 100:g}cm"
    if args.base_left_by:
        variant += f"_left_{args.base_left_by * 100:g}cm"
    if args.orbit_left_deg:
        variant += f"_orbit_left_{args.orbit_left_deg:g}deg"
    before_forward_variant = variant
    if args.base_forward_by:
        variant += f"_forward_{args.base_forward_by * 100:g}cm"
    before_turn_variant = variant
    if args.turn_right_deg:
        variant += f"_turn_right_{args.turn_right_deg:g}deg"
    source_variant = variant
    if args.head_camera:
        variant += "_head_camera"
    default_output = OUTPUT.with_name(variant)
    output = local_path(args.output or default_output)
    if (args.lower_by or args.base_left_by or args.orbit_left_deg or args.base_forward_by or args.turn_right_deg or args.head_camera) and output == OUTPUT:
        raise ValueError("A modified scene must use a separate folder to preserve the original G1 version")
    output.mkdir(parents=True, exist_ok=True)
    model, names = build_scene(poses, output, head_camera=args.head_camera)
    data = mujoco.MjData(model)
    nominal_stance = WholeBodyIK(model, mujoco.MjData(model), names, base_xy, base_yaw)
    turn_center = nominal_stance.foot_pos[:, :2].mean(axis=0)
    if args.turn_right_deg:
        turn_angle = -np.deg2rad(args.turn_right_deg)
        turn_rotation = Rotation.from_euler("z", turn_angle).as_matrix()[:2, :2]
        base_xy = turn_center + turn_rotation @ (base_before_turn - turn_center)
        base_yaw = yaw_before_turn + turn_angle
    poses["turn_center_xy_m"] = turn_center
    if args.render_saved:
        with np.load(output / "g1_wuji_ik_states.npz", allow_pickle=False) as f:
            if (not np.isclose(float(f.get("lower_by_m", 0.)), args.lower_by, rtol=0., atol=1e-12)
                    or not np.allclose(f["table_pos_m"], poses["table_pos_m"], rtol=0., atol=1e-12)
                    or not np.allclose(f.get("base_xy_m", [-.25, .20]), base_xy, rtol=0., atol=1e-12)
                    or not np.isclose(float(f.get("base_yaw_rad", -.55)), base_yaw, rtol=0., atol=1e-12)):
                raise ValueError("Saved IK states use a different scene height or G1 stance; solve again with the selected parameters")
            qpos = f["qpos"].copy()
        stats = json.loads((output / "ik_diagnostics.json").read_text())
    else:
        qpos, stats = solve_trajectory(model, data, names, poses, output, base_xy, base_yaw)
    if args.solve_only:
        return
    if stats["wrist_position_m"]["max"] > .003 or stats["wrist_rotation_rad"]["max"] > np.deg2rad(1):
        raise RuntimeError("IK wrist tracking has not reached 3 mm / 1 degree; inspect diagnostics before rendering")
    if stats["foot_position_m"]["max"] > .001:
        raise RuntimeError("Foot drift exceeds 1 mm; inspect IK diagnostics before rendering")
    count = render(model, data, qpos, poses, output, head_camera=args.head_camera)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=G1_DIR.parents[1], text=True).strip()
    report = dict(mode="whole_body_ik_reference_replay", physics_simulated=False, rl_started=False,
                  hand_mount_parent="right_wrist_yaw_link", g1_joints=29, wuji_finger_joints=20,
                  g1_model_source="https://github.com/unitreerobotics/unitree_mujoco", g1_model_commit=commit,
                  input=str(INPUT.relative_to(ROOT)), input_sha256=hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                  frames=count, fps=30, duration_s=count / 30, resolution=[1280, 720],
                  table_size_m=poses["table_size_m"].tolist(), table_pos_m=poses["table_pos_m"].tolist(),
                  lower_by_m=args.lower_by, scene_translation_m=[0., 0., -args.lower_by],
                  g1_left_shift_m=args.base_left_by, g1_left_translation_before_orbit_world_m=base_shift.tolist(),
                  g1_stance_translation_world_m=[*(base_xy - np.asarray(args.base_xy)).tolist(), 0.],
                  g1_nominal_base_xy_m=base_xy.tolist(), g1_nominal_base_yaw_rad=float(base_yaw),
                  g1_base_xy_before_orbit_m=base_before_orbit.tolist(),
                  g1_base_xy_before_forward_m=base_before_forward.tolist(),
                  g1_forward_shift_m=args.base_forward_by, g1_forward_translation_world_m=forward_shift.tolist(),
                  turn_right_deg=args.turn_right_deg, turn_world_yaw_delta_deg=-args.turn_right_deg,
                  turn_center_xy_m=turn_center.tolist(), turn_center_source="fixed_foot_target_midpoint",
                  g1_base_xy_before_turn_m=base_before_turn.tolist(), g1_base_yaw_before_turn_rad=float(yaw_before_turn),
                  orbit_left_deg=args.orbit_left_deg, orbit_yaw_delta_deg=float(np.rad2deg(orbit_angle)),
                  orbit_center_xy_m=orbit_center.tolist(), orbit_center_source="initial_scissors_reference_position",
                  table_top_height_m=float(poses["table_pos_m"][2] + poses["table_size_m"][2] / 2),
                  wrist_position_error_max_m=stats["wrist_position_m"]["max"],
                  wrist_orientation_error_max_deg=float(np.degrees(stats["wrist_rotation_rad"]["max"])),
                  foot_position_drift_max_m=stats["foot_position_m"]["max"],
                  finger_joint_error_max_rad=stats["finger_joint_max_error_rad"])
    if args.head_camera:
        report["head_camera"] = json.loads(HEAD_CAMERA_CONFIG.read_text())
        report["head_camera"].update(rgb_video="g1_head_rgb.mp4", fps=30, frames=count,
                                     inset_rectangle_px=[878, 118, 384, 216], synchronized_with_whole_body=True,
                                     auto_tracks_object=False)
        report["ik_states_sha256"] = hashlib.sha256((output / "g1_wuji_ik_states.npz").read_bytes()).hexdigest()
    visibility_path = output / "head_visibility.json"
    visibility_summary = "请打开下方逐帧视野结果查看剪刀的可见性检查。"
    if args.head_camera and visibility_path.exists():
        visibility = json.loads(visibility_path.read_text())
        report["head_visibility"] = visibility
        visibility_summary = (f"检查 {visibility['samples']} 个轨迹采样点："
                              f"{visibility['visible_frames']} 帧能看到剪刀，"
                              f"{visibility['full_geometry_in_frame_frames']} 帧整把剪刀的几何投影完全位于画面内。")
        if visibility["clipped_geometry_intervals"]:
            spans = "、".join(f"{v['start_s']:.2f}–{v['end_s']:.2f} 秒"
                             for v in visibility["clipped_geometry_intervals"])
            visibility_summary += f"部分几何越界的时间为 {spans}。可见像素检查已考虑手部及机器人遮挡。"
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.lower_by or args.base_left_by or args.orbit_left_deg or args.base_forward_by or args.turn_right_deg or args.head_camera:
        import os
        template = ("g1_wuji_turn_video.html" if args.head_camera and args.turn_right_deg else
                    "g1_wuji_forward_video.html" if args.head_camera and args.base_forward_by else
                    "g1_wuji_head_camera_video.html" if args.head_camera else
                    "g1_wuji_orbit_video.html" if args.orbit_left_deg else
                    "g1_wuji_shifted_video.html" if args.base_left_by else "g1_wuji_lowered_video.html")
        page = (ROOT / "scripts" / template).read_text()
        page = page.replace("__LOWER_CM__", f"{args.lower_by * 100:g}")
        page = page.replace("__LEFT_CM__", f"{args.base_left_by * 100:g}")
        page = page.replace("__ORBIT_DEG__", f"{args.orbit_left_deg:g}")
        page = page.replace("__FORWARD_CM__", f"{args.base_forward_by * 100:g}")
        page = page.replace("__TURN_RIGHT_DEG__", f"{args.turn_right_deg:g}")
        page = page.replace("__VISIBILITY_SUMMARY__", visibility_summary)
        page = page.replace("__TABLE_TOP_CM__", f"{report['table_top_height_m'] * 100:.1f}")
        page = page.replace("__ORIGINAL_PAGE__", os.path.relpath(OUTPUT / "index.html", output))
        page = page.replace("__PREVIOUS_PAGE__", os.path.relpath(OUTPUT.with_name("g1_wuji_lowered_10cm") / "index.html", output))
        before_orbit_variant = variant.rsplit("_orbit_left_", 1)[0]
        page = page.replace("__BEFORE_ORBIT_PAGE__", os.path.relpath(OUTPUT.with_name(before_orbit_variant) / "index.html", output))
        page = page.replace("__SOURCE_VERSION_PAGE__", os.path.relpath(OUTPUT.with_name(source_variant) / "index.html", output))
        if args.head_camera:
            before_forward_variant += "_head_camera"
            before_turn_variant += "_head_camera"
        page = page.replace("__BEFORE_FORWARD_PAGE__", os.path.relpath(OUTPUT.with_name(before_forward_variant) / "index.html", output))
        page = page.replace("__BEFORE_TURN_PAGE__", os.path.relpath(OUTPUT.with_name(before_turn_variant) / "index.html", output))
    else:
        page = (ROOT / "scripts/g1_wuji_video.html").read_text()
    (output / "index.html").write_text(page)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
