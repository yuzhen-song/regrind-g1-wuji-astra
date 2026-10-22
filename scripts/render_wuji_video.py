"""Record original Wuji geometry and saved poses through EGL, without RTX or RL.

MuJoCo is used only for forward kinematics and pixels. No mj_step is called.
An H5 input is a kinematic reference; an NPZ input contains actual Isaac states.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import h5py
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "source/regrind/regrind/assets"
JOINT_NAMES = [f"right_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5)]


def local_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"Input and output paths must stay within {ROOT}")
    return resolved


def load_poses(path: Path) -> dict:
    if path.suffix == ".h5":
        with h5py.File(path) as f:
            poses = {k: f[k][:] for k in (
                "robot_pos", "robot_quat", "robot_joints", "object_pos", "object_quat", "object_joint"
            )}
        poses.update(dt=1 / 120, kind="reference", object_scale=np.ones(3))
        scene = json.loads((ASSETS / "scenes/wuji_scissors.json").read_text())
        poses["table_size_m"] = np.asarray(scene["table_size_m"])
        poses["table_pos_m"] = np.array([*scene["table_center_xy_m"], scene["table_top_height_m"] - poses["table_size_m"][2] / 2])
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            poses = {k: f[k].copy() for k in f.files}
        if str(poses.get("kind")) != "isaac_physics":
            raise ValueError("NPZ must contain actual Isaac physics states")
        names = poses["robot_joint_names"].tolist()
        poses["robot_joints"] = poses["robot_joints"][:, [names.index(n) for n in JOINT_NAMES]]
        poses["kind"] = "isaac_physics"
        poses["dt"] = float(poses["dt"])
        # Legacy captures used the original 70 x 70 x 40 cm table. Render their
        # actual scene, rather than silently substituting today's smaller table.
        poses.setdefault("table_size_m", np.array([0.7, 0.7, 0.4]))
        poses.setdefault("table_pos_m", np.array([0, 0, 0.752]))
    else:
        raise ValueError("Expected original .h5 reference or recorded .npz physics states")
    length = len(poses["robot_pos"])
    for key in ("robot_pos", "robot_quat", "robot_joints", "object_pos", "object_quat", "object_joint"):
        if len(poses[key]) != length or not np.isfinite(poses[key]).all():
            raise ValueError(f"Invalid pose array: {key}")
    return poses


def make_model(scale: np.ndarray, width: int, height: int, table_size: np.ndarray,
               table_pos: np.ndarray) -> mujoco.MjModel:
    source = ASSETS / "mjcf/free_wuji_right_hand_full_simplified_v1.xml"
    tree = ET.parse(source)
    xml = tree.getroot()
    # Keep the original visual geometry and link transforms. Collision geometry
    # is irrelevant for this viewer: physics was already computed by Isaac Sim.
    for parent in xml.iter():
        for child in list(parent):
            if child.tag == "geom" and child.get("class") == "collision":
                parent.remove(child)
    for tag in ("contact", "actuator"):
        element = xml.find(tag)
        if element is not None:
            xml.remove(element)
    used_meshes = {g.get("mesh") for g in xml.iter("geom") if g.get("mesh")}
    asset = xml.find("asset")
    for mesh in list(asset):
        if mesh.tag == "mesh":
            if mesh.get("name") not in used_meshes:
                asset.remove(mesh)
            else:
                mesh.set("file", str((source.parent / mesh.get("file")).resolve()))
    world = xml.find("worldbody")
    hand = world.find("body[@name='root']")
    hand.insert(0, ET.Element("freejoint", name="hand_free"))
    compiler = xml.find("compiler")
    compiler.set("inertiafromgeom", "auto")
    ET.SubElement(xml, "visual")
    visual = xml.find("visual")
    ET.SubElement(visual, "global", offwidth=str(width), offheight=str(height))
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    ET.SubElement(visual, "headlight", ambient="0.4 0.4 0.4", diffuse="0.6 0.6 0.6")
    ET.SubElement(visual, "rgba", haze="0.07 0.09 0.12 1")
    ET.SubElement(asset, "texture", name="sky", type="skybox", builtin="gradient",
                  rgb1="0.06 0.08 0.11", rgb2="0.18 0.22 0.27", width="512", height="3072")
    ET.SubElement(world, "light", pos="0.0 -0.5 2.5", dir="0.0 0.3 -1", directional="true")
    ET.SubElement(world, "geom", name="table", type="box", size=" ".join(map(str, table_size / 2)),
                  pos=" ".join(map(str, table_pos)), rgba="0.5 0.5 0.5 1", contype="0", conaffinity="0")
    # scissors.urdf is the source geometry for the task's scissors_flattened.usd.
    urdf = ET.parse(ASSETS / "scissors/scissors.urdf").getroot()
    bottom = ET.SubElement(world, "body", name="scissors_bottom")
    ET.SubElement(bottom, "freejoint", name="object_free")
    top = ET.SubElement(bottom, "body", name="scissors_top")
    axis = urdf.find("joint/axis").get("xyz")
    ET.SubElement(top, "joint", name="scissors_joint", type="hinge", axis=axis)
    for name, body in (("bottom", bottom), ("top", top)):
        link = urdf.find(f"link[@name='{name}']")
        mesh = link.find("visual/geometry/mesh")
        mesh_scale = np.fromstring(mesh.get("scale"), sep=" ") * scale
        ET.SubElement(asset, "mesh", name=f"scissors_{name}",
                      file=str(ASSETS / "scissors" / mesh.get("filename")),
                      scale=" ".join(map(str, mesh_scale)))
        inertial = link.find("inertial")
        inertia = inertial.find("inertia")
        ET.SubElement(body, "inertial", pos=inertial.find("origin").get("xyz"),
                      mass=inertial.find("mass").get("value"),
                      fullinertia=" ".join(inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        ET.SubElement(body, "geom", type="mesh", mesh=f"scissors_{name}",
                      rgba="1.0 0.423529 0.039216 1", contype="0", conaffinity="0")
    return mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def set_pose(model: mujoco.MjModel, data: mujoco.MjData, poses: dict, index: int) -> None:
    for joint, pos, quat in (("hand_free", "robot_pos", "robot_quat"), ("object_free", "object_pos", "object_quat")):
        start = model.joint(joint).qposadr[0]
        data.qpos[start:start + 3] = poses[pos][index]
        data.qpos[start + 3:start + 7] = poses[quat][index] / np.linalg.norm(poses[quat][index])
    for j, name in enumerate(JOINT_NAMES):
        data.qpos[model.joint(name).qposadr[0]] = poses["robot_joints"][index, j]
    data.qpos[model.joint("scissors_joint").qposadr[0]] = np.asarray(poses["object_joint"][index]).item()
    data.time = index * poses["dt"]
    mujoco.mj_forward(model, data)


def validate_body_poses(model: mujoco.MjModel, data: mujoco.MjData, poses: dict) -> float | None:
    if "robot_body_pos" not in poses:
        return None
    # Check that the original MJCF and Isaac USD use matching link frames.
    names = poses["robot_body_names"].tolist()
    errors = []
    for frame in (0, len(poses["robot_pos"]) // 2, len(poses["robot_pos"]) - 1):
        set_pose(model, data, poses, frame)
        for i, name in enumerate(names):
            errors.append(np.linalg.norm(data.body(name).xpos - poses["robot_body_pos"][frame, i]))
    maximum = float(max(errors))
    if maximum > 0.002:
        raise ValueError(f"MJCF/Isaac link frame mismatch: {maximum:.6f} m; refusing misleading video")
    return maximum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/retargeted_traj/wujihand/scissors/retargeted_120fps.h5")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/visualization/small_table/wuji_reference.mp4")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--azimuth", type=float, default=135)
    parser.add_argument("--elevation", type=float, default=-30)
    parser.add_argument("--distance", type=float, default=0.70)
    args = parser.parse_args()
    if args.fps <= 0 or min(args.width, args.height) <= 0 or args.width % 2 or args.height % 2:
        parser.error("FPS and dimensions must be positive; dimensions must be even")
    source, output = local_path(args.input), local_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    poses = load_poses(source)
    model = make_model(poses["object_scale"], args.width, args.height, poses["table_size_m"], poses["table_pos_m"])
    data = mujoco.MjData(model)
    body_error = validate_body_poses(model, data, poses)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.06, -0.12, 1.06)
    camera.distance, camera.azimuth, camera.elevation = args.distance, args.azimuth, args.elevation
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    indices = np.rint(np.arange(0, (len(poses["robot_pos"]) - 1) * poses["dt"] + 1e-8, 1 / args.fps) / poses["dt"]).astype(int)
    font_path = Path(imageio.__file__).parents[1] / "matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"
    font = ImageFont.truetype(str(font_path), 21)
    is_physics = poses["kind"] == "isaac_physics"
    title = "Isaac Sim physics | zero residual, no RL" if is_physics else "Original reference | kinematic replay, no RL"
    z0 = float(poses["object_pos"][0, 2])
    peak = int(np.argmax(poses["object_pos"][:, 2]))
    selected = {0, int(indices[np.argmin(abs(indices - peak))]), int(indices[-1])}
    snapshots = []
    with mujoco.Renderer(model, height=args.height, width=args.width) as renderer:
        with imageio.get_writer(output, fps=args.fps, codec="libx264", quality=8, macro_block_size=1,
                                ffmpeg_params=["-movflags", "+faststart"]) as writer:
            for index in indices:
                set_pose(model, data, poses, int(index))
                renderer.update_scene(data, camera=camera, scene_option=options)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, args.width, 76), fill=(18, 24, 31))
                draw.text((18, 10), f"WujiHand + scissors  |  {title}", font=font, fill=(240, 242, 247))
                lift = (poses["object_pos"][index, 2] - z0) * 100
                table_width, table_depth = poses["table_size_m"][:2] * 100
                draw.text((18, 42), f"t = {index * poses['dt']:.2f} s    object rise = {lift:.2f} cm    table = {table_width:.0f} x {table_depth:.0f} cm", font=font, fill=(176, 209, 233))
                writer.append_data(np.asarray(frame))
                if index == 0:
                    frame.save(output.with_name(output.stem + "_preview.png"))
                if index in selected:
                    snapshots.append(frame.copy())
    contact = Image.new("RGB", (args.width * len(snapshots), args.height))
    for i, frame in enumerate(snapshots):
        contact.paste(frame, (i * args.width, 0))
    contact.save(output.with_suffix(".jpg"), quality=90)
    report = dict(input=str(source.relative_to(ROOT)), video=str(output.relative_to(ROOT)),
                  mode=poses["kind"], renderer=f"MuJoCo {mujoco.__version__} EGL (rendering only)",
                  frames=len(indices), fps=args.fps, width=args.width, height=args.height,
                  duration_s=len(indices) / args.fps, object_max_rise_m=float(poses["object_pos"][:, 2].max() - z0),
                  physics_engine="Isaac Sim 5.1" if is_physics else None,
                  table_size_m=poses["table_size_m"].tolist(), table_pos_m=poses["table_pos_m"].tolist(),
                  mjcf_isaac_max_body_error_m=body_error, rl_started=False)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    (output.parent / "index.html").write_text((ROOT / "scripts/visualization.html").read_text())
    (ROOT / "outputs/visualization/index.html").write_text((ROOT / "scripts/visualization_index.html").read_text())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
