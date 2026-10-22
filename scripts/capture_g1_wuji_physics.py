"""Capture actual PhysX joint/object states; supported pelvis, no RTX/RL."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from g1_wuji_physics_model import ASSETS, DEFAULT_OUTPUT, DEFAULT_REFERENCE, ROOT, prepare_robot, workspace_path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
parser.add_argument("--max_samples", type=int, default=None, help="Short diagnostic capture; normal replay uses every sample")
parser.add_argument("--astra_config", type=Path, help="Explicit bounded Astra closed-loop experiment config")
parser.add_argument("--astra_preflight_only", action="store_true", help="Inspect physics collider metadata; no stepping/render/API")
parser.add_argument("--scissors_audit", action="store_true", help="Save collision/hinge metadata with an unmodified baseline capture")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.headless:
    parser.error("Use --headless: this capture runs physics without RTX cameras")
astra_config, astra_ledger = None, None
if args.astra_preflight_only and args.astra_config is None:
    parser.error("--astra_preflight_only needs --astra_config")
if args.astra_config is not None:
    from astra_loop import load_config, write_json
    astra_config = load_config(args.astra_config, live=not args.astra_preflight_only)
    if workspace_path(args.reference) != Path(astra_config["reference"]) or workspace_path(args.output) != Path(astra_config["output"]):
        parser.error("Astra config paths must match --reference and --output")
    if not args.astra_preflight_only and astra_config.get("verify_collision_geometry_at_runtime") is not True:
        parser.error("Live trials require runtime cooked-shape ring verification")
    Path(astra_config["output"]).mkdir(parents=True, exist_ok=False)
    astra_config["graphics_gpu"] = int(os.environ.get("REGRIND_RENDER_GPU", "0"))
    write_json(Path(astra_config["output"])/"experiment_config.json", astra_config)
    if not args.astra_preflight_only:
        from astra_motion_client import BudgetLedger
        astra_ledger = BudgetLedger(astra_config["budget"], Path(astra_config["output"])/"budget.jsonl")
args.enable_cameras = False


class LocalAppLauncher(AppLauncher):
    def _resolve_device_settings(self, launcher_args):
        super()._resolve_device_settings(launcher_args)
        # IsaacLab otherwise forces graphics GPU 0 when device=cpu. Vulkan
        # active_gpu is a graphics ordinal; CUDA visibility does not select it.
        if launcher_args.get("device") == "cpu" and "REGRIND_RENDER_GPU" in os.environ:
            launcher_args["active_gpu"] = int(os.environ["REGRIND_RENDER_GPU"])
            launcher_args["physics_gpu"] = 0  # visible CUDA index; dynamics use CPU
            launcher_args["multi_gpu"] = False


app = LocalAppLauncher(args).app

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import SimulationContext
from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.core.utils.stage import get_current_stage
from pxr import Usd, UsdPhysics, PhysxSchema, Gf
from regrind.robots.free_wuji_right_hand import _WUJI_STIFFNESS, _WUJI_DAMPING
from regrind.objects.scissors import REAL_SCISSORS_OBJECT_CFG


def main():
    reference, output = workspace_path(args.reference), workspace_path(args.output)
    if output == reference or output.is_relative_to(reference):
        raise ValueError("Physics output must be separate from the preserved IK reference")
    output.mkdir(parents=True, exist_ok=True)
    (output/"physics_capture.json").write_text(json.dumps({"status":"running"})+"\n")
    source = reference / "g1_wuji_ik_states.npz"
    with np.load(source, allow_pickle=False) as archive:
        targets = {k: archive[k].copy() for k in archive.files}
    dt = float(targets["dt"])
    substeps = 4
    physics_dt = dt / substeps
    count = min(args.max_samples or len(targets["qpos"]), len(targets["qpos"]))
    if count < 2:
        raise ValueError("Need at least two samples")
    robot_xml = prepare_robot(output / "model")
    sim = SimulationContext(sim_utils.SimulationCfg(dt=physics_dt, device=args.device, gravity=(0.,0.,-9.81),
                            render_interval=1000000, enable_scene_query_support=astra_config is not None,
                            physx=sim_utils.PhysxCfg(solver_type=1)))
    enable_extension("isaacsim.asset.importer.mjcf")
    converter = MjcfConverter(MjcfConverterCfg(asset_path=str(robot_xml), usd_dir=str(output / "model/usd"),
                             usd_file_name="g1_wuji_physics_robot.usd", fix_base=True,
                             make_instanceable=False, self_collision=True))
    g1_names = targets["g1_joint_names"].tolist()
    finger_names = targets["finger_joint_names"].tolist()
    import xml.etree.ElementTree as ET
    joints = {j.get("name"):j for j in ET.parse(robot_xml).getroot().iter("joint")}
    g1_effort = {n:float(joints[n].get("actuatorfrcrange").split()[1]) for n in g1_names}
    stiffness = {n:(200. if "hip_pitch" in n or "knee" in n or "waist" in n else
                    150. if "hip" in n else 20. if "ankle" in n else 40.) for n in g1_names}
    damping = {n:(5. if "hip" in n or "knee" in n or "waist" in n else
                  2. if "ankle" in n else 10.) for n in g1_names}
    initial_joints = dict(zip(g1_names+finger_names, np.r_[targets["g1_joint_positions"][0],targets["finger_joint_positions"][0]].tolist()))
    robot = Articulation(ArticulationCfg(prim_path="/World/G1Wuji",
        spawn=sim_utils.UsdFileCfg(usd_path=converter.usd_path, activate_contact_sensors=True,
            joint_drive_props=sim_utils.JointDrivePropertiesCfg(drive_type="force", max_effort=1e6, max_velocity=1000.),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True, solver_position_iteration_count=32, solver_velocity_iteration_count=4)),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(targets["qpos"][0,:3]),rot=tuple(targets["qpos"][0,3:7]),
                                                  joint_pos=initial_joints,joint_vel={".*":0.}),
        soft_joint_pos_limit_factor=1.,
        actuators={
            "g1":ImplicitActuatorCfg(joint_names_expr=g1_names, stiffness=stiffness,damping=damping,
                                     effort_limit_sim=g1_effort,armature=.01),
            "wuji":ImplicitActuatorCfg(joint_names_expr=finger_names,
                stiffness={n:_WUJI_STIFFNESS[n]*400 for n in finger_names},
                damping={n:_WUJI_DAMPING[n]*400 for n in finger_names},
                effort_limit_sim=1e6,velocity_limit_sim=3.14),
        }))
    stage = get_current_stage()
    # The MJCF importer authors a second articulation API on its worldBody
    # container. Keep the actual pelvis articulation, as in the Wuji USD fix.
    world_body = stage.GetPrimAtPath("/World/G1Wuji/worldBody")
    if world_body.IsValid():
        world_body.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        world_body.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
    support_joint = UsdPhysics.FixedJoint.Get(stage,"/World/G1Wuji/joints/rootJoint_pelvis")
    if not support_joint:
        raise RuntimeError("Missing fixed pelvis support joint")
    pelvis_prim = stage.GetPrimAtPath("/World/G1Wuji/pelvis/pelvis")
    pelvis_prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    pelvis_prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
    # A fixed-base articulation is rooted at its joint to the world.
    UsdPhysics.ArticulationRootAPI.Apply(support_joint.GetPrim())
    PhysxSchema.PhysxArticulationAPI.Apply(support_joint.GetPrim())
    sim_utils.modify_articulation_root_properties(str(support_joint.GetPath()),
        sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True,
            solver_position_iteration_count=32,solver_velocity_iteration_count=4))
    print("SUPPORT BODIES",support_joint.GetBody0Rel().GetTargets(),support_joint.GetBody1Rel().GetTargets(),flush=True)
    def move_support(pose):
        support_joint.GetLocalPos0Attr().Set(Gf.Vec3f(*map(float,pose[:3])))
        support_joint.GetLocalRot0Attr().Set(Gf.Quatf(float(pose[3]),Gf.Vec3f(*map(float,pose[4:7]))))
    move_support(targets["qpos"][0,:7])
    scissors_cfg = REAL_SCISSORS_OBJECT_CFG.replace(prim_path="/World/Scissors")
    scissors_cfg.init_state = scissors_cfg.init_state.replace(pos=tuple(targets["object_target_pos"][0]),
                               rot=tuple(targets["object_target_quat"][0]),
                               joint_pos={"scissors_joint":float(targets["object_target_joint"][0])})
    scissors = Articulation(scissors_cfg)
    material = sim_utils.RigidBodyMaterialCfg(static_friction=1.,dynamic_friction=1.,restitution=0.)
    table_cfg = sim_utils.CuboidCfg(size=tuple(targets["table_size_m"]), collision_props=sim_utils.CollisionPropertiesCfg(),
                                   physics_material=material)
    table_cfg.func("/World/Table",table_cfg,translation=tuple(targets["table_pos_m"]))
    floor_cfg = sim_utils.GroundPlaneCfg(physics_material=material)
    floor_cfg.func("/World/Floor",floor_cfg)
    collision_counts = {name:sum(1 for p in stage.Traverse(Usd.TraverseInstanceProxies()) if
        str(p.GetPath()).startswith(path) and p.HasAPI(UsdPhysics.CollisionAPI))
        for name,path in [("robot","/World/G1Wuji/"),("scissors","/World/Scissors/"),("table","/World/Table")]}
    if any(n == 0 for n in collision_counts.values()):
        raise RuntimeError(f"Missing physical colliders: {collision_counts}")
    print("COLLISION COUNTS",collision_counts,flush=True)
    if args.scissors_audit and astra_config is None:
        from astra_loop import collider_report, write_json
        write_json(output/"scissors_collider_audit.json", collider_report(stage))
    contact_recorder = None
    if astra_config is not None:
        from astra_loop import ContactRecorder, collider_report, write_json, evaluation_for_joint_limits
        audit = collider_report(stage)
        write_json(output/"scissors_collider_audit.json", audit)
        if args.astra_preflight_only:
            write_json(output/"preflight_report.json", dict(status="collider_metadata_collected",
                physics_steps=0, api_calls=0, rendering_started=False,
                ring_holes_verified=False, note="Inspect cooked collision shapes before authorizing a closed-loop attempt."))
            (output/"physics_capture.json").write_text(json.dumps(dict(status="preflight_only",
                physics_simulated=False, physics_steps=0, reference=str(reference.relative_to(ROOT))))+"\n")
            return
        astra_config["evaluation"], scissors_limits = evaluation_for_joint_limits(astra_config, audit)
        initial_angle = float(targets["object_target_joint"][0])
        if not scissors_limits[0] <= initial_angle <= scissors_limits[1]:
            raise ValueError("Reference initializes the scissors outside its physical joint limits; fix before trials")
        write_json(output/"resolved_evaluation.json", astra_config["evaluation"])
        contact_recorder = ContactRecorder(stage)
    sim.reset()
    print("PHYSICS JOINTS",robot.joint_names,flush=True)
    print("PHYSICS BODIES",robot.body_names,flush=True)
    print("SCISSORS BODIES",scissors.body_names,flush=True)
    if set(robot.joint_names) != set(g1_names+finger_names):
        raise RuntimeError("Imported model must have exactly the 29 G1 and 20 Wuji joints")
    if not robot.is_fixed_base:
        raise RuntimeError("This version needs a supported pelvis")
    ordered_names = g1_names+finger_names
    order = [ordered_names.index(n) for n in robot.joint_names]
    commanded = np.c_[targets["g1_joint_positions"],targets["finger_joint_positions"]][:,order]
    root = torch.as_tensor(targets["qpos"][0,:7],device=sim.device,dtype=torch.float32).unsqueeze(0)
    q0 = torch.as_tensor(commanded[0],device=sim.device,dtype=torch.float32).unsqueeze(0)
    robot.write_root_pose_to_sim(root)
    robot.write_joint_state_to_sim(q0,torch.zeros_like(q0))
    scissors.write_root_state_to_sim(scissors.data.default_root_state.clone())
    scissors.write_joint_state_to_sim(scissors.data.default_joint_pos.clone(),scissors.data.default_joint_vel.clone())
    robot.reset()
    scissors.reset()
    sim.forward()
    # Use deterministic nominal friction; no randomization or policy is applied.
    for asset in (robot,scissors):
        materials = asset.root_physx_view.get_material_properties()
        materials[...,0:2] = 1.
        materials[...,2] = 0.
        asset.root_physx_view.set_material_properties(materials,indices=torch.tensor([0],dtype=torch.int32))
    if astra_config is not None:
        from astra_collision_probe import probe_rings
        probe, rings = probe_rings(scissors)
        write_json(output / "cooked_ring_probe.json", probe)
        write_json(output / "ring_calibration.json", rings)
        if not probe["verified"]:
            raise RuntimeError("Cooked PhysX rings do not have a verified finger-sized aperture")
        astra_config["collision_geometry_verified"] = True
        astra_config["ring_calibration"] = rings
        astra_config["ring_probe"] = probe
        from astra_loop import run_episode
        run_episode(astra_config, astra_ledger, sim=sim, robot=robot, scissors=scissors,
                    move_support=move_support, targets=targets, contacts=contact_recorder,
                    dt=dt, physics_dt=physics_dt)
        return
    root_rotations = Slerp(np.arange(count)*dt,Rotation.from_quat(targets["qpos"][:count,3:7],scalar_first=True))
    records = {k:[] for k in ("robot_root_state","robot_joint_pos","robot_joint_vel","robot_body_pos","robot_body_quat",
                             "object_root_state","object_joint_pos","object_joint_vel","object_body_pos","object_body_quat")}
    def record():
        for key, value in (
            ("robot_root_state",robot.data.root_link_state_w),
            ("robot_joint_pos",robot.data.joint_pos),("robot_joint_vel",robot.data.joint_vel),
            ("robot_body_pos",robot.data.body_link_pos_w),("robot_body_quat",robot.data.body_link_quat_w),
            ("object_root_state",scissors.data.root_link_state_w),
            ("object_joint_pos",scissors.data.joint_pos),("object_joint_vel",scissors.data.joint_vel),
            ("object_body_pos",scissors.data.body_link_pos_w),("object_body_quat",scissors.data.body_link_quat_w)):
            records[key].append(value[0].detach().cpu().numpy().copy())
    record()
    started = time.monotonic()
    for frame in range(1,count):
        for substep in range(1,substeps+1):
            alpha = substep/substeps
            now = (frame-1+alpha)*dt
            position = (1-alpha)*targets["qpos"][frame-1,:3]+alpha*targets["qpos"][frame,:3]
            quaternion = root_rotations(now).as_quat(scalar_first=True)
            move_support(np.r_[position,quaternion])
            root[:] = torch.as_tensor(np.r_[position,quaternion],device=sim.device,dtype=torch.float32)
            robot.write_root_pose_to_sim(root)
            goal = (1-alpha)*commanded[frame-1]+alpha*commanded[frame]
            robot.set_joint_position_target(torch.as_tensor(goal,device=sim.device,dtype=torch.float32).unsqueeze(0))
            robot.write_data_to_sim()
            scissors.write_data_to_sim()
            sim.step(render=False)
            robot.update(physics_dt)
            scissors.update(physics_dt)
        record()
        if frame%120 == 0:
            print(f"Physics {frame}/{count}: scissors z={records['object_root_state'][-1][2]:.4f} m",flush=True)
    arrays = {k:np.stack(v) for k,v in records.items()}
    if any(not np.isfinite(v).all() for v in arrays.values()):
        raise RuntimeError("Non-finite actual physics state; refusing to render")
    np.savez_compressed(output/"isaac_physics_states.npz",kind="isaac_physics",dt=dt,physics_dt=physics_dt,
        timestamps_s=np.arange(count)*dt,robot_joint_names=np.asarray(robot.joint_names),robot_body_names=np.asarray(robot.body_names),
        object_joint_names=np.asarray(scissors.joint_names),object_body_names=np.asarray(scissors.body_names),
        commanded_joint_positions=commanded[:count],commanded_root_poses=targets["qpos"][:count,:7],
        table_size_m=targets["table_size_m"],table_pos_m=targets["table_pos_m"],**arrays)
    z = arrays["object_root_state"][:,2]
    report = dict(status="complete",physics_engine="Isaac Sim 5.1 / PhysX",renderer="MuJoCo EGL, rendering only",physics_simulated=True,
        rl_started=False,policy_used=False,samples=count,physics_steps=(count-1)*substeps,dt_s=dt,physics_dt_s=physics_dt,
        duration_s=(count-1)*dt,pelvis_support="fixed-base articulation following the saved IK pelvis pose",
        free_standing_balance_tested=False,robot_joint_state_overwrites_after_initialization=0,
        object_state_overwrites_after_initialization=0,gravity_m_s2=[0.,0.,-9.81],
        object_max_rise_m=float(z.max()-z[0]),object_final_displacement_m=(arrays["object_root_state"][-1,:3]-arrays["object_root_state"][0,:3]).tolist(),
        robot_joint_tracking_error_max_rad=float(np.abs(arrays["robot_joint_pos"]-commanded[:count]).max()),
        reference=str(reference.relative_to(ROOT)),reference_states_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        table_size_m=targets["table_size_m"].tolist(),table_pos_m=targets["table_pos_m"].tolist(),
        robot_joints=49,body_gravity_enabled=True,self_collisions_enabled=True,collision_counts=collision_counts,
        friction=dict(static=1.,dynamic=1.,restitution=0.),
        g1_drive=dict(stiffness=stiffness,damping=damping,effort_limits=g1_effort,armature=.01),
        wuji_drive=dict(stiffness={n:_WUJI_STIFFNESS[n]*400 for n in finger_names},
                       damping={n:_WUJI_DAMPING[n]*400 for n in finger_names},velocity_limit=3.14,effort_limit=1e6),
        wall_time_seconds=time.monotonic()-started)
    (output/"physics_capture.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close(wait_for_replicator=False,skip_cleanup=True)
