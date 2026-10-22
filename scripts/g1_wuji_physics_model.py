"""Prepare the original G1/Wuji collision model for Isaac, inside REGRIND."""
from __future__ import annotations

import copy
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "source/regrind/regrind/assets"
DEFAULT_REFERENCE = ROOT / "outputs/visualization/small_tabel/g1_wuji_lowered_20cm_left_10cm_orbit_left_30deg_forward_10cm_turn_right_20deg_head_camera"
DEFAULT_OUTPUT = DEFAULT_REFERENCE.with_name(DEFAULT_REFERENCE.name + "_physics")


def workspace_path(path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("All inputs, models and recordings must stay inside REGRIND")
    return path


def prepare_robot(output: Path) -> Path:
    g1_dir = ROOT / "vendor/unitree_mujoco/unitree_robots/g1"
    hand_path = ASSETS / "mjcf/free_wuji_right_hand_full_simplified_v1.xml"
    scene = ET.parse(g1_dir / "g1_29dof.xml").getroot()
    scene.set("model", "g1_wuji_physics_robot")
    compiler = scene.find("compiler")
    compiler.attrib.pop("meshdir", None)
    compiler.set("balanceinertia", "true")
    for mesh in scene.find("asset"):
        mesh.set("file", str(g1_dir / "meshes" / mesh.get("file")))
    hand_xml = ET.parse(hand_path).getroot()
    for child in hand_xml.find("default"):
        scene.find("default").append(copy.deepcopy(child))
    for mesh in hand_xml.find("asset"):
        mesh = copy.deepcopy(mesh)
        mesh.set("file", str((hand_path.parent / mesh.get("file")).resolve()))
        scene.find("asset").append(mesh)
    pelvis = scene.find("worldbody/body")
    pelvis.set("pos", "0 0 0")
    for child in list(pelvis):
        if child.tag in ("joint", "freejoint"):
            pelvis.remove(child)
    for body in pelvis.iter("body"):
        for geom in list(body):
            if geom.tag == "geom" and geom.get("mesh") == "right_rubber_hand":
                body.remove(geom)
    hand = copy.deepcopy(hand_xml.find("worldbody/body"))
    hand.set("pos", "0.035 0 0")
    hand.set("quat", "0 0 0 1")
    pelvis.find(".//body[@name='right_wrist_yaw_link']").append(hand)
    if hand_xml.find("contact") is not None:
        scene.append(copy.deepcopy(hand_xml.find("contact")))
    # The Isaac MJCF importer joins mesh paths to the XML directory. Keep
    # copied meshes beside the generated model instead of absolute paths.
    mesh_dir = output / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for mesh in scene.find("asset"):
        original = Path(mesh.get("file"))
        filename = mesh.get("name") + original.suffix
        shutil.copyfile(original, mesh_dir / filename)
        mesh.set("file", "meshes/" + filename)
    for geom in scene.iter("geom"):
        if not geom.get("type") and not geom.get("mesh"):
            geom.set("type", "sphere")
    for tag in ("actuator", "sensor", "keyframe"):
        element = scene.find(tag)
        if element is not None:
            scene.remove(element)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "g1_wuji_physics_robot.xml"
    ET.indent(scene)
    path.write_bytes(ET.tostring(scene, encoding="utf-8", xml_declaration=True))
    return path
