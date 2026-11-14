"""CPU-only regression tests. No simulation, renderer, network or real key I/O."""
from __future__ import annotations

import copy
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from astra_baseline import BaselineError, _analyze_arrays, load_baseline, observation_schema
from astra_loop import ROOT, load_config, evaluation_for_joint_limits
from astra_motion import MotionError, MotionSession, decision_json_schema
from astra_motion_client import BudgetLedger, BudgetExceeded, build_request, request_json, APICallError
from astra_models import DEFAULT_MODEL
from astra_scissors_eval import ScissorsTaskEvaluator, RingAperture


class Journal(io.StringIO):
    def fileno(self):
        return 0


@contextmanager
def memory_ledger(overrides=None):
    config = dict(max_calls=3, max_total_tokens=100000, max_output_tokens=1000,
                  image_input_token_upper_bound=10000, max_wall_seconds=100,
                  max_sim_seconds=10, request_timeout_s=10,
                  image_token_bound_confirmed=True, reasoning_effort="medium")
    config.update(overrides or {})
    journal = Journal()
    @contextmanager
    def locked(self):
        yield journal
    with patch.object(BudgetLedger, "_locked", locked), patch.object(Path, "mkdir"), \
            patch("astra_motion_client.os.fsync"):
        yield BudgetLedger(config, ROOT / "outputs/astra_test_in_memory.jsonl")


class BudgetTests(unittest.TestCase):
    def test_call_and_token_cap(self):
        with memory_ledger({"max_calls": 1}) as ledger:
            ledger.reserve("one", 1000, 100)
            with self.assertRaises(BudgetExceeded):
                ledger.reserve("two", 10, 10)
            self.assertEqual(ledger.snapshot()["api_calls"], 1)
        with memory_ledger({"max_total_tokens": 100}) as ledger:
            with self.assertRaises(BudgetExceeded):
                ledger.reserve("large", 100, 10)
            self.assertEqual(ledger.snapshot()["api_calls"], 0)

    def test_sim_time_never_resets_or_exceeds(self):
        with memory_ledger() as ledger:
            ledger.record_sim_time(2.)
            with self.assertRaises(BudgetExceeded):
                ledger.check_sim_advance(1.)
            with self.assertRaises(BudgetExceeded):
                ledger.check_sim_advance(11.)
            self.assertEqual(ledger.snapshot()["sim_time_s"], 2.)

    def test_late_step_still_accounted_but_no_new_action(self):
        with patch("astra_motion_client.time.time", return_value=100.):
            with memory_ledger() as ledger:
                ledger.check_sim_advance(.1)
                with patch("astra_motion_client.time.time", return_value=201.):
                    ledger.record_sim_time(.1)
                    self.assertEqual(ledger.snapshot()["sim_time_s"], .1)
                    with self.assertRaises(BudgetExceeded):
                        ledger.check()

    def test_unknown_usage_locks_and_retains_reservation(self):
        with memory_ledger() as ledger:
            ledger.reserve("one", 1000, 100)
            with self.assertRaises(BudgetExceeded):
                ledger.complete("one", None)
            self.assertEqual(ledger.snapshot()["total_tokens"], 1100)
            with self.assertRaises(BudgetExceeded):
                ledger.check()

    def test_reported_usage_reconciles(self):
        with memory_ledger() as ledger:
            ledger.reserve("one", 1000, 100)
            ledger.complete("one", dict(input_tokens=12, output_tokens=7, total_tokens=19))
            self.assertEqual(ledger.snapshot()["total_tokens"], 19)

    def test_cache_writes_reconcile_at_correct_rate(self):
        prices=dict(input_usd_per_million=10, cached_input_usd_per_million=1,
                    cache_write_usd_per_million=12.5, output_usd_per_million=50, max_output_tokens=8192)
        with memory_ledger(prices) as ledger:
            ledger.reserve("one",20000,8192)
            ledger.complete("one",dict(input_tokens=10111,output_tokens=2449,total_tokens=12560,
                input_tokens_details=dict(cached_tokens=0,cache_write_tokens=10108)))
            self.assertAlmostEqual(ledger.snapshot()["cost_usd"],.24883)

    def test_cost_cap_reserves_worst_cache_rate(self):
        with memory_ledger(dict(input_usd_per_million=10,output_usd_per_million=50,max_cost_usd=.012)) as ledger:
            with self.assertRaises(BudgetExceeded):
                ledger.reserve("one",1000,1)  # Ordinary input would fit; cache writes do not.

    def test_invalid_cache_breakdown_stops(self):
        with memory_ledger() as ledger:
            ledger.reserve("one",100,100)
            with self.assertRaises(BudgetExceeded):
                ledger.complete("one",dict(input_tokens=10,output_tokens=5,total_tokens=15,
                    input_tokens_details=dict(cached_tokens=8,cache_write_tokens=8)))


class RequestTests(unittest.TestCase):
    def images(self):
        return [dict(camera=c, path=str(ROOT / f"outputs/{c}.png"), time_s=1.)
                for c in ("head", "hand_closeup")]

    def test_actual_image_payload_and_redacted_audit(self):
        with patch.object(Path, "stat", return_value=SimpleNamespace(st_size=16)), \
                patch.object(Path, "read_bytes", return_value=b"\x89PNG\r\n\x1a\nexample"):
            payload, audit, _ = build_request({}, self.images(), decision_json_schema(), system_prompt="inspect")
        parts = payload["input"][1]["content"]
        self.assertEqual(len([x for x in parts if x["type"] == "input_image"]), 2)
        self.assertTrue(next(x for x in parts if x["type"] == "input_image")["image_url"].startswith("data:image/png;base64,"))
        self.assertNotIn("base64,", json.dumps(audit))
        self.assertFalse(payload["store"])

    def test_unsynchronized_views_rejected(self):
        images = self.images()
        images[1]["time_s"] = 1.1
        with patch.object(Path, "stat", return_value=SimpleNamespace(st_size=16)), \
                patch.object(Path, "read_bytes", return_value=b"\x89PNG\r\n\x1a\nexample"):
            with self.assertRaises(ValueError):
                build_request({}, images, decision_json_schema(), system_prompt="inspect")

    def test_secrets_cannot_be_logged(self):
        with self.assertRaises(ValueError):
            build_request({"nested": {"api_key": "dummy"}}, [], {}, system_prompt="inspect")

    def test_dry_run_never_reads_key_or_network(self):
        with patch("astra_motion_client.build_request", return_value=({}, {}, 10)), \
                patch("astra_motion_client.load_key", side_effect=AssertionError("key accessed")), \
                patch("astra_motion_client.urllib.request.build_opener", side_effect=AssertionError("network accessed")):
            result = request_json({}, [], {}, system_prompt="inspect", dry_run=True)
            self.assertFalse(result["network_used"])

    def test_timeout_reserves_once_without_retry(self):
        with memory_ledger() as ledger, \
                patch("astra_motion_client.build_request", return_value=({}, {}, 100)), \
                patch("astra_motion_client.load_key", return_value="test-placeholder"), \
                patch("astra_motion_client._write_new"), \
                patch("astra_motion_client.urllib.request.build_opener") as opener:
            opener.return_value.open.side_effect = TimeoutError()
            with self.assertRaises(APICallError):
                request_json({}, [], {}, ledger=ledger, log_dir=ROOT / "outputs", system_prompt="inspect")
            self.assertEqual(opener.return_value.open.call_count, 1)
            self.assertEqual(ledger.snapshot()["api_calls"], 1)
            self.assertEqual(ledger.snapshot()["total_tokens"], 1100)


class TaskTests(unittest.TestCase):
    def setUp(self):
        mesh = np.array([[-.02,-.02,-.002],[.02,.02,.002]])
        rings = [RingAperture(n, np.array([-.05,-.05]), .001, np.ones((100,100), bool),
                             -.002,.002,True,"synthetic_test") for n in ("bottom","top")]
        self.evaluator = ScissorsTaskEvaluator(dict(table_top_z_m=0), rings, {n:mesh for n in ("bottom","top")})
        self.state = dict(time_s=0., object_body_names=["bottom","top"],
            object_body_pos=[[0,0,.1],[.15,0,.1]], object_body_quat=[[1,0,0,0]]*2,
            robot_body_names=["right_palm_link","right_finger1_link2","right_finger2_link2"],
            robot_body_pos=[[0,0,.15],[0,0,.1],[.15,0,.1]], robot_body_quat=[[1,0,0,0]]*3,
            object_joint_pos=[.6], collision_geometry_verified=True,
            finger_segments=[dict(finger="right_finger1",point0=[0,0,.09],point1=[0,0,.11]),
                             dict(finger="right_finger2",point0=[.15,0,.09],point1=[.15,0,.11])])
        self.contacts = dict(available=True,items=[dict(actor0=f"/World/Scissors/{n}",
            actor1=f"/World/G1Wuji/right_finger{i}_link2",position=[0,0,.1],normal=[0,0,1],
            impulse=[0,0,.001],separation=0.) for i,n in ((1,"bottom"),(2,"top"))])

    def step(self, t, angle=.1):
        self.state.update(time_s=t,object_joint_pos=[angle])
        return self.evaluator.update(self.state,self.contacts)

    def two_cycles(self):
        return [self.step(t,a) for t,a in ((0,.6),(.05,.1),(.10,.6),(.15,.1))][-1]

    def test_two_real_cycles_and_continuous_hold_required(self):
        result = self.two_cycles()
        self.assertEqual(result["completed_cycles"], 2)
        self.assertFalse(result["success"])
        for t in np.arange(.20,2.16,.05):
            result = self.step(float(t))
        self.assertTrue(result["success"], result)

    def test_table_support_blocks_success(self):
        self.contacts["items"].append(dict(actor0="/World/Scissors/bottom",actor1="/World/Table",
            position=[0,0,0],normal=[0,0,1],impulse=[0,0,.01],separation=0.))
        result=self.two_cycles()
        self.assertEqual(result["completed_cycles"],0)
        self.assertIn("external_support", result["reasons"])

    def test_all_geometry_must_clear_table(self):
        self.state["object_body_pos"][1][2]=.02
        result=self.two_cycles()
        self.assertIn("insufficient_whole_object_clearance",result["reasons"])
        self.assertFalse(result["success"])

    def test_missing_ring_or_collision_evidence_blocks(self):
        self.state["finger_segments"]=[]
        self.state["collision_geometry_verified"]=False
        result=self.two_cycles()
        self.assertEqual(result["completed_cycles"],0)
        self.assertIn("finger_ring_insertion_unverified",result["reasons"])
        self.assertIn("collision_geometry_unverified",result["reasons"])

    def test_gap_or_loss_resets_cycles(self):
        self.two_cycles()
        result=self.step(.5)
        self.assertEqual(result["completed_cycles"],0)
        self.assertIn("observation_gap",result["reasons"])

    def test_missing_contacts_fail_closed(self):
        self.contacts["available"]=False
        result=self.two_cycles()
        self.assertIn("contacts_unavailable",result["reasons"])

    def test_penetration_triggers_stop(self):
        self.contacts["items"][0]["separation"]=-.01
        self.assertTrue(self.step(0)["unsafe"])

    def test_cycle_thresholds_follow_physical_limits(self):
        audit=dict(revolute_joints=[dict(lower_limit_deg=0.,upper_limit_deg=90.)])
        thresholds,limits=evaluation_for_joint_limits({},audit)
        self.assertAlmostEqual(thresholds["closed_angle_rad"],np.pi/10)
        self.assertAlmostEqual(thresholds["open_angle_rad"],.4*np.pi)
        with self.assertRaises(ValueError):
            evaluation_for_joint_limits({"evaluation":{"open_angle_rad":4.}},audit)


class ActualCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=load_config(ROOT / "configs/astra_experiment.example.json")
        cls.baseline=load_baseline(cls.config["reference"],cls.config["baseline_physics"])

    def test_existing_baseline_is_failure_and_tracking_error_is_named(self):
        packet=self.baseline["packet"]
        self.assertFalse(packet["physical_outcome"]["grasp_success_verified"])
        self.assertEqual(packet["tracking"]["max_joint_error"]["joint_name"],"right_wrist_yaw_joint")
        self.assertAlmostEqual(packet["tracking"]["max_joint_error"]["abs_error_rad"],.8734457821,places=7)
        self.assertTrue(packet["provenance"]["capture_report_reference_hash_verified"])

    def test_physics_mapping_and_hold_use_cpu_fk_only(self):
        from astra_scene import SceneBridge
        scene=SceneBridge(self.config["reference"])
        with patch.object(scene.mujoco,"Renderer",side_effect=AssertionError("renderer forbidden")), \
                patch.object(scene.mujoco,"mj_step",side_effect=AssertionError("dynamics forbidden")):
            for state in self.baseline["snapshots"]:
                scene.snapshot_qpos(state)
                self.assertLess(scene.last_alignment_report["max_body_position_error_m"],.002)
            state=self.baseline["snapshots"][0]
            wi=state["robot_body_names"].index("root")
            fi=[state["robot_joint_names"].index(n) for n in scene.reference.finger_names]
            obs=dict(episode_id="test",observation_id="test:0",step_id=0,actual_time_s=0.,
                wrist_position=state["robot_body_pos"][wi],wrist_quaternion_wxyz=state["robot_body_quat"][wi],
                finger_positions=[state["robot_joint_pos"][i] for i in fi])
            session=MotionSession(scene.reference,scene.motion_limits(),"test")
            decision={k:None for k in decision_json_schema()["required"]}
            decision.update(decision_id="hold",episode_id="test",observation_id="test:0",step_id=0,
                trajectory_version=0,action="insert",reason="test",expected_effect="hold",duration_s=.05,
                execute_steps=6,keyframes=[dict(t_s=.05,position_world_m=obs["wrist_position"],
                quaternion_wxyz=obs["wrist_quaternion_wxyz"],finger_positions_rad=obs["finger_positions"])])
            solution=scene.solve_segment(session.prepare(decision,obs),state)
            self.assertEqual(solution["joint_positions"].shape,(6,49))
            np.testing.assert_allclose(solution["joint_positions"],np.tile(state["robot_joint_pos"],(6,1)),atol=1e-6)

    def test_empty_budget_blocks_live_before_resources(self):
        with self.assertRaises(ValueError):
            load_config(ROOT / "configs/astra_experiment.example.json",live=True)

    def test_replanning_after_stance_offset_does_not_jump_root(self):
        """Synthetic measured stance drift, CPU FK/IK only, no dynamics."""
        from astra_scene import SceneBridge
        scene=SceneBridge(self.config["reference"])
        state=copy.deepcopy(self.baseline["snapshots"][0])
        offset=np.array([.014,-.005,0.])
        state["robot_root_state"][:3]=(np.array(state["robot_root_state"][:3])+offset).tolist()
        state["robot_body_pos"]=(np.array(state["robot_body_pos"])+offset).tolist()
        wi=state["robot_body_names"].index("root")
        fi=[state["robot_joint_names"].index(n) for n in scene.reference.finger_names]
        obs=dict(episode_id="drift",observation_id="drift:0",step_id=0,actual_time_s=0.,
            wrist_position=state["robot_body_pos"][wi],wrist_quaternion_wxyz=state["robot_body_quat"][wi],
            finger_positions=[state["robot_joint_pos"][i] for i in fi])
        session=MotionSession(scene.reference,scene.motion_limits(),"drift")
        decision={k:None for k in decision_json_schema()["required"]}
        decision.update(decision_id="move",episode_id="drift",observation_id="drift:0",step_id=0,
            trajectory_version=0,action="insert",reason="test",expected_effect="smooth replan",duration_s=1.,
            execute_steps=120,keyframes=[dict(t_s=1.,
                position_world_m=(np.array(obs["wrist_position"])+[.02,-.02,-.005]).tolist(),
                quaternion_wxyz=obs["wrist_quaternion_wxyz"],finger_positions_rad=obs["finger_positions"])])
        original_feet=scene.solver.foot_pos.copy()
        with patch.object(scene.mujoco,"Renderer",side_effect=AssertionError("renderer forbidden")), \
                patch.object(scene.mujoco,"mj_step",side_effect=AssertionError("dynamics forbidden")):
            result=scene.solve_segment(session.prepare(decision,obs),state)
        self.assertGreater(result["diagnostics"]["initial_foot_offset_m"],.01)
        self.assertLess(result["diagnostics"]["maxima"]["root_speed_m_s"],scene.config["root_speed_m_s"])
        self.assertFalse(result["diagnostics"]["target_clipped"])
        np.testing.assert_allclose(scene.solver.foot_pos,original_feet)

    def test_loop_rejects_stale_action_then_executes_only_prefix(self):
        """In-memory backend, not a physics simulation. No files are written."""
        from astra_loop import run_episode
        state=copy.deepcopy(self.baseline["snapshots"][0])
        class Tensor:
            def __init__(self, value): self.value=np.asarray(value,dtype=float)
            def __getitem__(self,key): return Tensor(self.value[key])
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return self.value
            def unsqueeze(self,axis): return Tensor(np.expand_dims(self.value,axis))
        class Asset:
            def __init__(self,prefix):
                self.joint_names=state[prefix+"_joint_names"]
                self.body_names=state[prefix+"_body_names"]
                self.data=SimpleNamespace(**{name:Tensor([state[prefix+key]]) for name,key in
                    (("root_link_state_w","_root_state"),("joint_pos","_joint_pos"),
                     ("joint_vel","_joint_vel"),("body_link_pos_w","_body_pos"),("body_link_quat_w","_body_quat"))})
            def write_data_to_sim(self): pass
            def update(self,dt): pass
        class Robot(Asset):
            def write_root_pose_to_sim(self,value):
                np.testing.assert_allclose(value.value[0],state["robot_root_state"][:7],atol=1e-6)
            def set_joint_position_target(self,value):
                np.testing.assert_allclose(value.value[0],state["robot_joint_pos"],atol=1e-6)
        class Backend:
            device="cpu"
            calls=0
            def step(self,*,render):
                assert render is False
                self.calls+=1
        robot,scissors,backend=Robot("robot"),Asset("object"),Backend()
        contacts=SimpleNamespace(begin=lambda:None,result=lambda:{"available":True,"items":[]})
        with np.load(Path(self.config["reference"])/"g1_wuji_ik_states.npz",allow_pickle=False) as data:
            targets={key:data[key].copy() for key in data.files}
        wrist=state["robot_body_names"].index("root")
        fingers=[state["robot_joint_pos"][state["robot_joint_names"].index(name)] for name in targets["finger_joint_names"]]
        decision={key:None for key in decision_json_schema()["required"]}
        decision.update(decision_id="hold",episode_id="unit-test",observation_id="unit-test:0",step_id=0,
            trajectory_version=0,action="insert",reason="unit test",expected_effect="hold",duration_s=.05,
            execute_steps=2,keyframes=[dict(t_s=.05,position_world_m=state["robot_body_pos"][wrist],
                quaternion_wxyz=state["robot_body_quat"][wrist],finger_positions_rad=fingers)])
        stale=copy.deepcopy(decision); stale.update(decision_id="stale",trajectory_version=999)
        stop={key:None for key in decision_json_schema()["required"]}
        stop.update(decision_id="stop",episode_id="unit-test",observation_id="unit-test:2",step_id=2,
            trajectory_version=1,action="stop",reason="unit test complete",expected_effect="no more execution")
        config=dict(self.config, output=str(ROOT/".runtime/astra_in_memory_test"))
        config["loaded_trial_memory"]={"trials":[{"source":"test-memory-only"}]}
        packets=[]
        responses=iter([{},stale,decision,stop])
        def response(packet,*args,**kwargs):
            packets.append(packet)
            return next(responses)
        with redirect_stdout(io.StringIO()), memory_ledger(dict(max_calls=None, max_cost_usd=12.,
                model=DEFAULT_MODEL, input_usd_per_million=2., output_usd_per_million=10.)) as ledger, patch.dict("sys.modules",{"torch":SimpleNamespace(
                as_tensor=lambda value,**kwargs:Tensor(value),float32="float32")}), \
                patch("astra_loop.uuid.uuid4",return_value=SimpleNamespace(hex="unit-test")), \
                patch("astra_loop.render_observations",return_value=[]) as render, \
                patch("astra_motion_client.request_json",side_effect=response), \
                patch("astra_loop.write_json"), patch("astra_loop.append_event") as event, \
                patch("numpy.savez_compressed"), patch.object(Path,"write_text"), \
                patch("astra_scissors_eval.ScissorsTaskEvaluator") as evaluator:
            evaluator.return_value.update.return_value={"success":False,"unsafe":False}
            run_episode(config,ledger,sim=backend,robot=robot,scissors=scissors,
                move_support=lambda pose:None,targets=targets,contacts=contacts,dt=1/120,physics_dt=1/480)
            self.assertEqual(backend.calls,8)  # Two permitted steps, four substeps each.
            self.assertEqual(render.call_count,3)  # Baseline + initial + new actual state.
            self.assertAlmostEqual(ledger.snapshot()["sim_time_s"],2/120)
            self.assertEqual(packets[-1]["last_execution_receipt"]["executed_steps"],2)
            self.assertEqual(packets[-1]["last_execution_receipt"]["discarded_suffix_steps"],4)
            self.assertEqual(packets[-1]["prior_trial_memory"],config["loaded_trial_memory"])
            response=packets[-1]["last_execution_receipt"]["executed_response"]
            self.assertAlmostEqual(response["end_time_s"],2/120)
            self.assertEqual(response["fingers"]["commanded_end_rad"],fingers)
            self.assertIn("progress_feedback",packets[-1])
            self.assertIn("reference_overview",packets[-1])
            self.assertTrue(any(c.args[1].get("status")=="rejected" for c in event.call_args_list))


if __name__ == "__main__":
    unittest.main()
