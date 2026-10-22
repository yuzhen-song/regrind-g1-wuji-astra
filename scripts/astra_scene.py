"""CPU kinematics bridge and explicitly invoked, isolated camera rendering.

SceneBridge never advances physics and never creates a renderer. Only the
--render CLI opens an EGL context, after checking recorded Isaac body poses.
The preserved reference scene and its resources are loaded without copying or
editing them. Scissors poses are observation data, never robot commands.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from astra_motion import MotionError, MotionLimits, MotionReference

ROOT = Path(__file__).resolve().parents[1]


def workspace_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("All scene resources and outputs must stay inside REGRIND")
    return path


def _array(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise MotionError(f"{name}: expected finite shape {shape}, received {array.shape}")
    return array


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise MotionError(f"{name} must be a positive finite number")
    return float(value)


def _quaternion(value, name):
    quaternion = _array(value, (4,), name)
    norm = np.linalg.norm(quaternion)
    if abs(norm - 1) > 1e-3:
        raise MotionError(f"{name} must be a unit quaternion in wxyz order")
    return quaternion / norm


def _validate_xml_resources(path, visited=None):
    """Follow only resources explicitly named in the scene; never scan a folder."""
    path = workspace_path(path)
    visited = set() if visited is None else visited
    if path in visited:
        raise ValueError("Cyclic scene include")
    visited.add(path)
    tree = ET.parse(path).getroot()
    if tree.find("extension") is not None:
        raise ValueError("Scene plugins are not supported in the motion bridge")
    compiler = tree.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    texturedir = compiler.get("texturedir", "") if compiler is not None else ""
    assetdir = compiler.get("assetdir", "") if compiler is not None else ""
    for element in tree.iter():
        filename = element.get("file")
        if not filename:
            continue
        directory = meshdir or assetdir if element.tag == "mesh" else texturedir or assetdir if element.tag == "texture" else ""
        resource = workspace_path(path.parent / directory / filename)
        if not resource.is_file():
            raise FileNotFoundError(f"Explicit scene resource is missing: {resource}")
        if element.tag == "include":
            _validate_xml_resources(resource, visited)


class SceneBridge:
    def __init__(self, reference_dir, limits_config=None):
        # Importing MuJoCo and the existing IK class creates no GL context.
        from g1_wuji_ik import WholeBodyIK
        import mujoco
        self.mujoco, self.WholeBodyIK = mujoco, WholeBodyIK
        self.reference_dir = workspace_path(reference_dir)
        scene_file = workspace_path(self.reference_dir / "g1_wuji_scene.xml")
        _validate_xml_resources(scene_file)
        self.model = mujoco.MjModel.from_xml_path(str(scene_file))
        self.data = mujoco.MjData(self.model)
        with np.load(workspace_path(self.reference_dir / "g1_wuji_ik_states.npz"), allow_pickle=False) as saved:
            self.targets = {key: saved[key].copy() for key in saved.files}
        self.g1_names = tuple(str(name) for name in self.targets["g1_joint_names"])
        self.finger_names = tuple(str(name) for name in self.targets["finger_joint_names"])
        if len(self.g1_names) != 29 or len(self.finger_names) != 20 or len(set(self.g1_names + self.finger_names)) != 49:
            raise MotionError("Reference must identify exactly 29 G1 and 20 Wuji joints")
        self.reference = MotionReference(self.targets["wrist_target_pos"], self.targets["wrist_target_quat"],
                                         self.targets["finger_joint_positions"], self.finger_names,
                                         float(self.targets["dt"]))
        self.g1_q = np.array([self.model.joint(n).qposadr[0] for n in self.g1_names])
        self.finger_q = np.array([self.model.joint(n).qposadr[0] for n in self.finger_names])
        self.base_q = self.model.joint("floating_base_joint").qposadr[0]
        self.object_q = self.model.joint("object_free").qposadr[0]
        self.scissors_q = self.model.joint("scissors_joint").qposadr[0]
        self.g1_ranges = np.array([self.model.jnt_range[self.model.joint(n).id] for n in self.g1_names])
        self.finger_ranges = np.array([self.model.jnt_range[self.model.joint(n).id] for n in self.finger_names])
        defaults = dict(workspace_margin_m=.15, wrist_speed_m_s=.3, wrist_angular_speed_rad_s=2.,
                        finger_speed_rad_s=3.14, max_candidate_steps=1200, g1_joint_speed_rad_s=3.,
                        root_speed_m_s=.15, root_angular_speed_rad_s=1., ik_max_iterations=80,
                        wrist_position_tolerance_m=.003, wrist_rotation_tolerance_rad=math.radians(1),
                        foot_position_tolerance_m=.001, foot_rotation_tolerance_rad=math.radians(.5),
                        com_xy_tolerance_m=.05)
        self.stance_mode = "restore_reference"
        if limits_config is not None:
            if isinstance(limits_config,dict):
                limits_config = dict(limits_config)
                self.stance_mode = limits_config.pop("stance_mode", "restore_reference")
            if self.stance_mode not in ("restore_reference", "measured_hold"):
                raise MotionError("Unknown stance mode")
            if not isinstance(limits_config, dict) or set(limits_config) - set(defaults):
                raise MotionError("Unknown SceneBridge limit configuration field")
            defaults.update(limits_config)
        for key, value in defaults.items():
            _positive(value, key)
        for key in ("max_candidate_steps", "ik_max_iterations"):
            if int(defaults[key]) != defaults[key]:
                raise MotionError(f"{key} must be an integer")
            defaults[key] = int(defaults[key])
        if defaults["max_candidate_steps"] > 1200 or defaults["ik_max_iterations"] > 250:
            raise MotionError("CPU solver bound exceeds 1200 samples / 250 iterations")
        self.config = defaults
        self.last_alignment_report = None
        # Reconstruct the original stance constructor, then restore exact saved
        # foot/COM objectives. Initializing it does not alter the reference file.
        self.solver = WholeBodyIK(self.model, self.data, list(self.g1_names),
                                  _array(self.targets["base_xy_m"], (2,), "base_xy_m"),
                                  float(self.targets["base_yaw_rad"]))
        self.solver.foot_pos = _array(self.targets["foot_target_pos"], (2, 3), "foot_target_pos").copy()
        self.solver.foot_rot = _array(self.targets["foot_target_rot"], (2, 3, 3), "foot_target_rot").copy()
        self.solver.com_target = _array(self.targets["com_target_xy"], (2,), "com_target_xy").copy()
        self.model.camera("g1_head_rgb")  # Missing configured camera is a hard error.

    def motion_limits(self):
        margin = self.config["workspace_margin_m"]
        return MotionLimits(finger_lower=self.finger_ranges[:, 0], finger_upper=self.finger_ranges[:, 1],
                            finger_speed_rad_s=np.full(20, self.config["finger_speed_rad_s"]),
                            workspace_lower=self.reference.positions.min(axis=0) - margin,
                            workspace_upper=self.reference.positions.max(axis=0) + margin,
                            wrist_speed_m_s=self.config["wrist_speed_m_s"],
                            wrist_angular_speed_rad_s=self.config["wrist_angular_speed_rad_s"],
                            max_candidate_steps=self.config["max_candidate_steps"])

    def snapshot_qpos(self, snapshot):
        """Map actual Isaac state to MJCF, rejecting every unmatched body/joint."""
        if not isinstance(snapshot, dict):
            raise MotionError("Snapshot must be a JSON object")
        qpos = self.model.qpos0.copy()
        for prefix, start in (("robot", self.base_q), ("object", self.object_q)):
            state = np.asarray(snapshot[prefix + "_root_state"], dtype=float)
            if state.shape not in {(7,), (13,)} or not np.isfinite(state).all():
                raise MotionError(f"{prefix}_root_state must have 7 or 13 finite entries")
            qpos[start:start+3] = state[:3]
            qpos[start+3:start+7] = _quaternion(state[3:7], prefix + " root quaternion")
        names = tuple(str(n) for n in snapshot["robot_joint_names"])
        if len(names) != 49 or set(names) != set(self.g1_names + self.finger_names):
            raise MotionError("Actual robot joint names do not match the preserved model")
        positions = _array(snapshot["robot_joint_pos"], (len(names),), "robot_joint_pos")
        for name, value in zip(names, positions):
            qpos[self.model.joint(name).qposadr[0]] = value
        if list(snapshot["object_joint_names"]) != ["scissors_joint"]:
            raise MotionError("Expected the actual scissors articulation joint")
        qpos[self.scissors_q] = _array(snapshot["object_joint_pos"], (1,), "object_joint_pos")[0]
        if "table_size_m" in snapshot:
            if not np.allclose(_array(snapshot["table_size_m"], (3,), "table_size_m"), self.targets["table_size_m"], rtol=0, atol=1e-6):
                raise MotionError("Recorded table dimensions differ from the scene")
        if "table_pos_m" in snapshot:
            if not np.allclose(_array(snapshot["table_pos_m"], (3,), "table_pos_m"), self.targets["table_pos_m"], rtol=0, atol=1e-6):
                raise MotionError("Recorded table position differs from the scene")
        time_s = snapshot.get("time_s", snapshot.get("actual_time_s"))
        if isinstance(time_s, bool) or not isinstance(time_s, (int, float)) or not math.isfinite(time_s) or time_s < 0:
            raise MotionError("Snapshot requires nonnegative time_s")
        self.data.qpos[:] = qpos
        self.data.time = time_s
        self.mujoco.mj_forward(self.model, self.data)
        errors, angles, compared = [], [], []
        for prefix in ("robot", "object"):
            bodies = list(snapshot[prefix + "_body_names"])
            if not bodies or len(set(bodies)) != len(bodies):
                raise MotionError(f"Invalid {prefix} body names")
            body_pos = _array(snapshot[prefix + "_body_pos"], (len(bodies), 3), prefix + " body positions")
            body_quat = _array(snapshot[prefix + "_body_quat"], (len(bodies), 4), prefix + " body rotations")
            for name, pos, quat in zip(bodies, body_pos, body_quat):
                mapped = {"bottom": "scissors_bottom", "top": "scissors_top"}.get(str(name), str(name))
                try:
                    body_id = self.model.body(mapped).id
                except KeyError as error:
                    raise MotionError(f"Actual body has no model counterpart: {name}") from error
                errors.append(float(np.linalg.norm(self.data.xpos[body_id] - pos)))
                observed_rotation = Rotation.from_quat(_quaternion(quat, str(name)), scalar_first=True)
                rendered_rotation = Rotation.from_matrix(self.data.xmat[body_id].reshape(3, 3))
                angles.append(float((observed_rotation * rendered_rotation.inv()).magnitude()))
                compared.append(mapped)
        required = {self.model.body(i).name for i in range(1, self.model.nbody)}
        if set(compared) != required or len(compared) != len(required):
            raise MotionError("Actual body pose list must cover the entire robot and scissors exactly once")
        report = dict(matched_bodies=len(compared), max_body_position_error_m=max(errors),
                      max_body_rotation_error_rad=max(angles), time_s=float(time_s))
        self.last_alignment_report = report
        if max(errors) > .002 or max(angles) > math.radians(.5):
            raise MotionError(f"Isaac/MJCF frame mismatch: {max(errors):.6g} m, {math.degrees(max(angles)):.6g} deg")
        return qpos.copy()

    def _solve_target(self, position, quaternion, fingers):
        """Use the existing IK objectives, with feasible line search, no clipping."""
        self.data.qpos[self.finger_q] = fingers
        target_rotation = Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
        self.mujoco.mj_forward(self.model, self.data)
        solver = self.solver
        for iteration in range(self.config["ik_max_iterations"]):
            # Do not let soft posture/COM regularization move a hand that is
            # already at its measured hold target. This also avoids an artificial
            # first-sample pelvis jump when replanning after a pause.
            current = solver.measure(position, target_rotation)
            if (current["wrist_position_m"] <= min(1e-5, self.config["wrist_position_tolerance_m"])
                    and current["wrist_rotation_rad"] <= min(1e-4, self.config["wrist_rotation_tolerance_rad"])
                    and current["foot_position_m"] <= self.config["foot_position_tolerance_m"]
                    and current["foot_rotation_rad"] <= self.config["foot_rotation_tolerance_rad"]
                    and current["com_xy_m"] <= self.config["com_xy_tolerance_m"]):
                break
            matrix, error = solver.system(position, target_rotation)
            hessian = matrix.T @ matrix + np.eye(len(solver.variables)) * .015
            delta = np.linalg.solve(hessian, matrix.T @ error)
            if not np.isfinite(delta).all():
                raise MotionError("Nonfinite inverse-kinematics update")
            delta *= min(1., .12 / max(float(np.max(np.abs(delta))), 1e-12))
            if float(np.max(np.abs(delta))) < 1e-6:
                break
            original = self.data.qpos.copy()
            velocity = np.zeros(self.model.nv)
            velocity[solver.variables] = delta
            accepted = False
            for backtrack in range(20):
                self.data.qpos[:] = original
                self.mujoco.mj_integratePos(self.model, self.data.qpos, velocity, 0.5 ** backtrack)
                joints = self.data.qpos[self.g1_q]
                if np.all(joints >= self.g1_ranges[:, 0]) and np.all(joints <= self.g1_ranges[:, 1]):
                    accepted = True
                    break
            if not accepted:
                self.data.qpos[:] = original
                raise MotionError("IK cannot remain within G1 joint limits; candidate rejected")
            self.mujoco.mj_forward(self.model, self.data)
        measurements = solver.measure(position, target_rotation)
        for metric, bound in (("wrist_position_m", "wrist_position_tolerance_m"),
                              ("wrist_rotation_rad", "wrist_rotation_tolerance_rad"),
                              ("foot_position_m", "foot_position_tolerance_m"),
                              ("foot_rotation_rad", "foot_rotation_tolerance_rad"),
                              ("com_xy_m", "com_xy_tolerance_m")):
            if not math.isfinite(measurements[metric]) or measurements[metric] > self.config[bound]:
                raise MotionError(f"IK {metric}={measurements[metric]:.6g} exceeds {self.config[bound]:.6g}; rejected")
        measurements["iterations"] = iteration + 1
        return measurements

    def solve_segment(self, candidate, snapshot):
        """Solve all N future samples from actual t=0, returning only robot targets.

        Targets start at dt, exactly matching PreparedSegment. The caller executes
        only execute_steps. Any invalid target rejects the entire candidate.
        """
        n = candidate.n_steps
        if not 1 <= n <= self.config["max_candidate_steps"]:
            raise MotionError("Candidate exceeds bounded IK sample count")
        dt = _positive(candidate.sample_dt, "candidate sample_dt")
        if abs(dt - self.reference.dt) > 1e-10:
            raise MotionError("Candidate rate differs from the preserved reference")
        positions = _array(candidate.positions, (n, 3), "candidate positions")
        quaternions = _array(candidate.quaternions_wxyz, (n, 4), "candidate quaternions")
        fingers = _array(candidate.finger_positions, (n, 20), "candidate fingers")
        if not np.allclose(candidate.sample_times_s, np.arange(1, n+1)*dt, rtol=0, atol=1e-9):
            raise MotionError("Candidate samples must start at dt and use the reference interval")
        for quaternion in quaternions:
            _quaternion(quaternion, "candidate quaternion")
        if np.any(fingers < self.finger_ranges[:, 0]) or np.any(fingers > self.finger_ranges[:, 1]):
            raise MotionError("Candidate finger targets exceed model joint limits")
        initial = self.snapshot_qpos(snapshot)
        # Measured feet can slide slightly while the supported pelvis moves.
        # Jumping straight back to the archived stance at the first dt caused
        # an artificial root-speed violation. Restore all secondary objectives
        # continuously from the measured pose, while keeping every speed limit.
        stance_pos = self.solver.foot_pos.copy()
        stance_rot = self.solver.foot_rot.copy()
        stance_com = self.solver.com_target.copy()
        measured_feet = self.data.site_xpos[self.solver.feet].copy()
        measured_rot = self.data.site_xmat[self.solver.feet].reshape(2,3,3).copy()
        measured_com = self.data.subtree_com[self.solver.pelvis,:2].copy()
        goal_feet = measured_feet if self.stance_mode == "measured_hold" else stance_pos
        goal_rot = measured_rot if self.stance_mode == "measured_hold" else stance_rot
        goal_com = measured_com if self.stance_mode == "measured_hold" else stance_com
        foot_distance = float(np.linalg.norm(measured_feet-stance_pos,axis=1).max())
        rotations = [Slerp([0.,1.], Rotation.from_matrix(np.stack([a,b])))
                     for a,b in zip(measured_rot,goal_rot)]
        foot_angle = max(float((Rotation.from_matrix(a)*Rotation.from_matrix(b).inv()).magnitude())
                         for a,b in zip(measured_rot,goal_rot))
        recovery_s = max(1.,float(np.linalg.norm(measured_feet-goal_feet,axis=1).max())/.02,foot_angle/.1,
                         float(np.linalg.norm(measured_com-goal_com))/.03)
        self.solver.posture = initial[self.g1_q].copy()
        self.solver.base_nominal = initial[self.base_q:self.base_q+3].copy()
        self.solver.base_rotation = Rotation.from_quat(
            initial[self.base_q+3:self.base_q+7], scalar_first=True).as_matrix()
        robot_names = [str(n) for n in snapshot["robot_joint_names"]]
        joint_q = np.array([self.model.joint(name).qposadr[0] for name in robot_names])
        old_root, old_joints = initial[self.base_q:self.base_q+7].copy(), initial[joint_q].copy()
        per_joint_speed = np.array([self.config["finger_speed_rad_s"] if name in self.finger_names else
                                    self.config["g1_joint_speed_rad_s"] for name in robot_names])
        roots, joints, metrics = [], [], []
        try:
            for index in range(n):
                alpha = min(1.,(index+1)*dt/recovery_s)
                self.solver.foot_pos = (1-alpha)*measured_feet+alpha*goal_feet
                self.solver.foot_rot = np.stack([r(alpha).as_matrix() for r in rotations])
                self.solver.com_target = (1-alpha)*measured_com+alpha*goal_com
                measurement = self._solve_target(positions[index], quaternions[index], fingers[index])
                root = self.data.qpos[self.base_q:self.base_q+7].copy()
                joint = self.data.qpos[joint_q].copy()
                linear = float(np.linalg.norm(root[:3] - old_root[:3]) / dt)
                angular = float((Rotation.from_quat(root[3:], scalar_first=True) *
                                 Rotation.from_quat(old_root[3:], scalar_first=True).inv()).magnitude() / dt)
                speed = np.abs(joint - old_joints) / dt
                if linear > self.config["root_speed_m_s"] + 1e-8 or angular > self.config["root_angular_speed_rad_s"] + 1e-8:
                    raise MotionError(f"Sample {index}: supported-root speed exceeds limit ({linear:.5g} m/s, {angular:.5g} rad/s)")
                if np.any(speed > per_joint_speed + 1e-8):
                    worst = int(np.argmax(speed / per_joint_speed))
                    raise MotionError(f"Sample {index}: {robot_names[worst]} speed {speed[worst]:.5g} rad/s exceeds limit")
                measurement.update(root_speed_m_s=linear, root_angular_speed_rad_s=angular,
                                   max_joint_speed_rad_s=float(speed.max()))
                roots.append(root); joints.append(joint); metrics.append(measurement)
                old_root, old_joints = root, joint
        finally:
            self.solver.foot_pos = stance_pos
            self.solver.foot_rot = stance_rot
            self.solver.com_target = stance_com
            # Solving a rejected/successful candidate never changes physical state,
            # and leaves the renderer's local model at the measured starting state.
            self.data.qpos[:] = initial
            self.mujoco.mj_forward(self.model, self.data)
        return dict(root_poses=np.asarray(roots), joint_positions=np.asarray(joints),
                    diagnostics=dict(samples=n, first_target_time_s=dt, execute_steps=candidate.execute_steps,
                                     start_source="actual_physics_snapshot", joint_names=robot_names,
                                     reference_stance_preserved=self.stance_mode == "restore_reference" and n*dt >= recovery_s,
                                     stance_mode=self.stance_mode,
                                     secondary_objectives_start_at_measured_state=True,
                                     stance_recovery_s=recovery_s, initial_foot_offset_m=foot_distance,
                                     target_clipped=False, retimed=False,
                                     alignment=self.last_alignment_report,
                                     maxima={key: max(row[key] for row in metrics) for key in metrics[0]}))


def render_snapshots(snapshot_file, reference_dir, output):
    """Explicit rendering entry point: requires prior user GPU approval."""
    # Must be set before importing MuJoCo through SceneBridge.
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    from PIL import Image
    snapshots = json.loads(workspace_path(snapshot_file).read_text(encoding="utf-8"))
    if isinstance(snapshots, dict):
        snapshots = [snapshots]
    if not isinstance(snapshots, list) or not snapshots:
        raise ValueError("Render input must contain one or more actual snapshots")
    if len(snapshots) > 32:
        raise ValueError("At most 32 synchronized camera pairs per rendering request")
    output = workspace_path(output)
    if output.exists():
        raise FileExistsError("Render output must be a new directory; existing recordings are preserved")
    if not output.is_relative_to(ROOT / "outputs/visualization/small_table"):
        raise ValueError("New camera frames must be organized under outputs/visualization/small_table")
    scene = SceneBridge(reference_dir)
    qposes, alignment = [], []
    for snapshot in snapshots:
        qposes.append(scene.snapshot_qpos(snapshot))
        alignment.append(dict(scene.last_alignment_report))
    mujoco = scene.mujoco
    detail = mujoco.MjvCamera()
    detail.lookat[:] = (.03, -.08, 1.05 - float(scene.targets["lower_by_m"]))
    detail.distance, detail.azimuth, detail.elevation = .55, 135, -30
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    output.mkdir(parents=True, exist_ok=False)
    images = []
    with mujoco.Renderer(scene.model, height=360, width=640) as renderer:
        for index, (snapshot, qpos) in enumerate(zip(snapshots, qposes)):
            scene.data.qpos[:] = qpos
            scene.data.time = float(snapshot.get("time_s", snapshot.get("actual_time_s")))
            mujoco.mj_forward(scene.model, scene.data)
            for camera, view in (("head", "g1_head_rgb"), ("hand_closeup", detail)):
                renderer.update_scene(scene.data, camera=view, scene_option=options)
                path = output / f"{index:03d}_{camera}.png"
                Image.fromarray(renderer.render()).save(path)
                images.append(dict(camera=camera, path=str(path), time_s=scene.data.time))
    (output / "images.json").write_text(json.dumps(images, indent=2) + "\n", encoding="utf-8")
    (output / "alignment.json").write_text(json.dumps(alignment, indent=2) + "\n", encoding="utf-8")
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, required=True, metavar="SNAPSHOTS_JSON")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images = render_snapshots(args.render, args.reference, args.output)
    print(json.dumps({"status": "rendered_actual_snapshots", "images": len(images), "simulation_steps": 0}))


if __name__ == "__main__":
    main()
