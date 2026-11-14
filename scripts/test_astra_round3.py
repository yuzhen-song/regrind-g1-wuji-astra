"""Round-3 CPU regressions: mocked HTTP, synthetic motion, read-only old records.

No real credentials, simulator, renderer, or GPU calls are permitted here.
"""
import unittest
from unittest.mock import patch

import numpy as np

from astra_loop import ROOT, load_config
from astra_memory import (ProgressMonitor, SegmentEvidence, ContactWatch, GraspMemory, current_ring_geometry, load_trial_memory,
                          reference_overview, reference_interval_stats)
from astra_models import DEFAULT_MODEL
from astra_motion import MotionError, MotionLimits, MotionReference, MotionSession, decision_json_schema
from astra_motion_client import APICallError, BudgetExceeded, request_json
from test_astra_experiment import memory_ledger


PRICES = dict(model=DEFAULT_MODEL, input_usd_per_million=2., output_usd_per_million=10.,
              cached_input_usd_per_million=.1, cache_write_usd_per_million=2.5, max_cost_usd=12.)


class UnlimitedBudgetTests(unittest.TestCase):
    def test_explicit_null_runs_past_the_old_call_cap(self):
        with memory_ledger(dict(PRICES, max_calls=None)) as ledger:
            for i in range(20):
                ledger.reserve(str(i), 100, 10)
                ledger.complete(str(i), dict(input_tokens=100, output_tokens=10, total_tokens=110))
            self.assertEqual(ledger.snapshot()["api_calls"], 20)
            self.assertIsNone(ledger.snapshot()["api_call_limit"])
            self.assertFalse(ledger.call_limit_reached())

    def test_unlimited_calls_still_require_and_obey_money_time_and_tokens(self):
        with self.assertRaisesRegex(ValueError, "cost cap"):
            with memory_ledger({"max_calls": None}):
                pass
        with memory_ledger(dict(PRICES, max_calls=None, max_cost_usd=.0004)) as ledger:
            ledger.reserve("first", 100, 10)
            ledger.complete("first", dict(input_tokens=100, output_tokens=10, total_tokens=110))
            with self.assertRaises(BudgetExceeded):
                ledger.reserve("second", 100, 10)
            self.assertEqual(ledger.snapshot()["api_calls"], 1)
        with memory_ledger(dict(PRICES, max_calls=None, max_total_tokens=100)) as ledger:
            with self.assertRaises(BudgetExceeded):
                ledger.reserve("large", 100, 10)
        with patch("astra_motion_client.time.time", return_value=100.):
            with memory_ledger(dict(PRICES, max_calls=None)) as ledger:
                with patch("astra_motion_client.time.time", return_value=201.):
                    with self.assertRaises(BudgetExceeded):
                        ledger.reserve("late", 10, 10)

    def test_sol_cache_prices_are_used(self):
        with memory_ledger(PRICES) as ledger:
            ledger.reserve("one", 1500, 200)
            ledger.complete("one", dict(input_tokens=1000, output_tokens=100, total_tokens=1100,
                input_tokens_details=dict(cached_tokens=200, cache_write_tokens=300)))
            self.assertAlmostEqual(ledger.snapshot()["cost_usd"], .00277)

    def test_standard_tier_and_supported_reasoning_are_explicit(self):
        for override in ({"model": "unknown"}, {"reasoning_effort": "none"},
                         {"service_tier": "ultrafast"}, {"max_calls": 0}, {"max_calls": True}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                with memory_ledger(dict(PRICES, **override)):
                    pass


class CountedRequestTests(unittest.TestCase):
    def payload(self):
        return dict(model=DEFAULT_MODEL, max_output_tokens=1000, input=[], text={},
                    reasoning={"effort": "medium"}, truncation="disabled")

    def response(self, model=DEFAULT_MODEL):
        return dict(model=model, status="completed", usage=dict(input_tokens=50, output_tokens=10, total_tokens=60),
                    output=[dict(type="message", content=[dict(type="output_text", text='{"action":"test_only"}')])])

    def config(self, **extra):
        return dict(PRICES, count_input_tokens_before_send=True, image_input_token_upper_bound=None,
                    image_token_bound_confirmed=False, **extra)

    def test_counted_images_schema_and_selected_model_before_generation(self):
        with memory_ledger(self.config()) as ledger, \
                patch("astra_motion_client.build_request", return_value=(self.payload(), {}, 999999)), \
                patch("astra_motion_client.load_key", return_value="test-placeholder"), \
                patch("astra_motion_client._write_new"), \
                patch("astra_motion_client._post_json", side_effect=[{"input_tokens": 50}, self.response()]) as post:
            decision = request_json({}, [], {}, ledger=ledger, log_dir=ROOT/"outputs", system_prompt="test")
            self.assertEqual(decision, {"action": "test_only"})
            self.assertTrue(post.call_args_list[0].args[0].endswith("/responses/input_tokens"))
            self.assertTrue(post.call_args_list[1].args[0].endswith("/responses"))
            self.assertEqual(post.call_args_list[0].args[1]["model"], DEFAULT_MODEL)
            self.assertEqual(post.call_args_list[0].args[1]["input"], self.payload()["input"])
            self.assertEqual(post.call_args_list[0].args[1]["text"], self.payload()["text"])
            self.assertEqual(ledger.snapshot()["input_token_count_requests"], 1)
            self.assertEqual(ledger.snapshot()["api_calls"], 1)
            self.assertEqual(ledger.snapshot()["total_tokens"], 60)

    def test_count_failure_does_not_fall_back_or_send_generation(self):
        for result in (TimeoutError(), {"input_tokens": True}, {"input_tokens": -1}):
            effects = [result] if isinstance(result, Exception) else None
            with self.subTest(result=type(result).__name__), memory_ledger(self.config()) as ledger, \
                    patch("astra_motion_client.build_request", return_value=(self.payload(), {}, 10)), \
                    patch("astra_motion_client.load_key", return_value="test-placeholder"), \
                    patch("astra_motion_client._write_new"), \
                    patch("astra_motion_client._post_json", side_effect=effects, return_value=result) as post:
                with self.assertRaises(APICallError):
                    request_json({}, [], {}, ledger=ledger, log_dir=ROOT/"outputs", system_prompt="test")
                self.assertEqual(post.call_count, 1)
                self.assertEqual(ledger.snapshot()["api_calls"], 0)

    def test_counted_cost_rejection_happens_before_generation(self):
        config = self.config(); config["max_cost_usd"] = .00001
        with memory_ledger(config) as ledger, \
                patch("astra_motion_client.build_request", return_value=(self.payload(), {}, 10)), \
                patch("astra_motion_client.load_key", return_value="test-placeholder"), \
                patch("astra_motion_client._write_new"), \
                patch("astra_motion_client._post_json", return_value={"input_tokens": 50}) as post:
            with self.assertRaises(BudgetExceeded):
                request_json({}, [], {}, ledger=ledger, log_dir=ROOT/"outputs", system_prompt="test")
            self.assertEqual(post.call_count, 1)
            self.assertEqual(ledger.snapshot()["api_calls"], 0)

    def test_wrong_response_model_is_not_accepted_as_a_sol_decision(self):
        with memory_ledger(self.config()) as ledger, \
                patch("astra_motion_client.build_request", return_value=(self.payload(), {}, 10)), \
                patch("astra_motion_client.load_key", return_value="test-placeholder"), \
                patch("astra_motion_client._write_new"), \
                patch("astra_motion_client._post_json", side_effect=[{"input_tokens": 50}, self.response("gpt-6-astra")]):
            with self.assertRaisesRegex(APICallError, "model"):
                request_json({}, [], {}, ledger=ledger, log_dir=ROOT/"outputs", system_prompt="test")
            self.assertTrue(ledger.snapshot()["blocked"])
            self.assertEqual(ledger.snapshot()["total_tokens"], 50+1024+1000)

    def test_dry_run_with_counter_reads_neither_key_nor_network(self):
        with memory_ledger(self.config()) as ledger, \
                patch("astra_motion_client.build_request", return_value=(self.payload(), {}, 10)), \
                patch("astra_motion_client.load_key", side_effect=AssertionError("key forbidden")), \
                patch("astra_motion_client._post_json", side_effect=AssertionError("network forbidden")):
            preview = request_json({}, [], {}, ledger=ledger, system_prompt="test", dry_run=True)
            self.assertTrue(preview["input_token_counting_enabled"])
            self.assertIsNone(preview["image_token_reservation"])


class RetimedReferenceTests(unittest.TestCase):
    def setUp(self):
        self.dt = .05
        t = np.arange(41)*self.dt
        self.ref = MotionReference(np.column_stack([.02*np.sin(t*3), t*0, t*0]),
            np.tile([1.,0.,0.,0.], (41,1)), np.tile((.1*np.sin(3*t))[:,None], (1,20)),
            tuple(f"finger_{j}" for j in range(20)), self.dt)
        self.limits = MotionLimits(-np.ones(20), np.ones(20), np.full(20,2.), -np.ones(3), np.ones(3), 1., 4.)
        self.session = MotionSession(self.ref, self.limits, "test")
        self.obs = dict(episode_id="test", observation_id="zero", step_id=0, actual_time_s=0.,
            wrist_position=[0.,0.,0.], wrist_quaternion_wxyz=[1.,0.,0.,0.], finger_positions=[0.]*20)

    def decision(self, **changes):
        d = {key:None for key in decision_json_schema()["required"]}
        d.update(decision_id="first", episode_id="test", observation_id="zero", step_id=0,
                 trajectory_version=0, action="edit", reason="test", expected_effect="preserve curves",
                 duration_s=.8, transition_s=.1, execute_steps=16,
                 delta_position_world_m=[.01,0,0], reference_end_s=.4)
        d.update(changes)
        return d

    def final(self, candidate, count):
        return dict(self.obs, observation_id="next", step_id=count, actual_time_s=count*self.dt,
            wrist_position=candidate.positions[count-1].tolist(),
            wrist_quaternion_wxyz=candidate.quaternions_wxyz[count-1].tolist(),
            finger_positions=candidate.finger_positions[count-1].tolist())

    def test_slow_edit_preserves_intermediate_finger_curve_and_partial_cursor(self):
        candidate = self.session.prepare(self.decision(), self.obs)
        p, _, f = self.ref.sample(candidate.reference_times_s)
        np.testing.assert_allclose(candidate.finger_positions, f)
        np.testing.assert_allclose(candidate.positions[1:], p[1:]+[.01,0,0])
        self.assertTrue(candidate.receipt["retimed"])
        receipt = self.session.commit(candidate.candidate_id, 4, self.final(candidate,4))
        self.assertAlmostEqual(receipt["actual_time_s"], .2)
        self.assertAlmostEqual(receipt["reference_time_s"], .1)
        np.testing.assert_allclose(self.ref.finger_positions[0], 0.)

    def test_keep_can_speed_up_and_select_a_previous_segment_without_resetting_physics(self):
        first = self.session.prepare(self.decision(action="keep", delta_position_world_m=None), self.obs)
        after = self.final(first, 16)
        self.session.commit(first.candidate_id, 16, after)
        second = self.decision(action="keep", delta_position_world_m=None, decision_id="retry",
            observation_id="next", step_id=16, trajectory_version=1, reference_start_s=.1,
            reference_end_s=.9, duration_s=.4, execute_steps=8)
        candidate = self.session.prepare(second, after)
        self.assertTrue(candidate.receipt["reference_reselected"])
        self.assertAlmostEqual(candidate.receipt["previous_reference_cursor_s"], .4)
        end = dict(after, observation_id="end", step_id=24, actual_time_s=1.2,
            wrist_position=candidate.positions[-1].tolist(),
            wrist_quaternion_wxyz=candidate.quaternions_wxyz[-1].tolist(),
            finger_positions=candidate.finger_positions[-1].tolist())
        receipt = self.session.commit(candidate.candidate_id, 8, end)
        self.assertAlmostEqual(receipt["actual_time_s"], 1.2)
        self.assertAlmostEqual(receipt["reference_time_s"], .9)

    def test_rewind_only_changes_reference_selection_not_actual_clock(self):
        first = self.session.prepare(self.decision(), self.obs)
        after = self.final(first, 16)
        self.session.commit(first.candidate_id, 16, after)
        candidate = self.session.prepare(self.decision(decision_id="retry", observation_id="next", step_id=16,
            trajectory_version=1, reference_start_s=0., reference_end_s=.2), after)
        end = dict(after, observation_id="end", step_id=32, actual_time_s=1.6,
            wrist_position=candidate.positions[-1].tolist(), wrist_quaternion_wxyz=candidate.quaternions_wxyz[-1].tolist(),
            finger_positions=candidate.finger_positions[-1].tolist())
        self.session.commit(candidate.candidate_id, 16, end)
        self.assertAlmostEqual(self.session.reference_time_s, .2)
        self.assertAlmostEqual(self.session.actual_time_s, 1.6)

    def test_invalid_reference_slice_rejected(self):
        for changes in ({"reference_start_s": -1}, {"reference_start_s": 2.},
                        {"reference_end_s": 0.}, {"reference_end_s": 2.1},
                        {"reference_start_s": .5, "reference_end_s": .4}):
            with self.subTest(changes=changes), self.assertRaises(MotionError):
                self.session.prepare(self.decision(**changes), self.obs)

    def test_overview_covers_the_full_reference(self):
        outline = reference_overview(self.ref)
        self.assertEqual(outline["reference_times_s"][0], 0.)
        self.assertEqual(outline["reference_times_s"][-1], 2.)
        self.assertEqual(len(outline["finger_positions"]),17)

    def test_speed_peaks_are_not_hidden_by_sparse_reference_anchors(self):
        p = np.zeros((41,3)); p[1,0]=.01
        reference = MotionReference(p,self.ref.quaternions_wxyz,self.ref.finger_positions,self.ref.finger_names,.05)
        stats = reference_interval_stats(reference,0.,.4,self.limits)
        self.assertAlmostEqual(stats["native_peak_wrist_speed_m_s"],.2)
        self.assertAlmostEqual(stats["wrist_speed_peak_reference_time_s"],0.)
        self.assertGreater(stats["minimum_uniform_duration_from_command_speeds_s"],0.)


class MemoryAndProgressTests(unittest.TestCase):
    def test_contact_cooldown_queues_release_until_next_observation(self):
        watch = ContactWatch()
        empty = {"diagnostics": {}}
        touch = {"diagnostics": {"hand_contact_bodies": ["finger"]}}
        watch.update(empty,0)
        self.assertIsNotNone(watch.update(touch,.1))
        self.assertIsNone(watch.update(empty,.2))
        self.assertIsNotNone(watch.update(empty,.36))
        self.assertIsNone(watch.update(empty,.7))

    def test_insertion_finger_identity_change_triggers_observation(self):
        watch = ContactWatch()
        watch.update({"diagnostics": {"ring_finger_matches": {"top": ["finger1"]}}},0)
        result = watch.update({"diagnostics": {"ring_finger_matches": {"top": ["finger2"]}}},.3)
        self.assertIsNotNone(result)

    def test_transient_progress_is_retained_but_endpoint_stays_explicit(self):
        progress = ProgressMonitor()
        for _ in range(3):
            progress.update({"executed_steps": 10, "task_evaluation": {"diagnostics": {}}})
        progress.update({"executed_steps": 10, "task_evaluation": {"diagnostics": {}},
            "segment_evidence": {"hand_contact_bodies_seen": ["finger"], "peak_clearance_m": .01}})
        result = progress.packet()
        self.assertFalse(result["strategy_change_recommended"])
        self.assertEqual(result["latest_measured_metrics"]["hand_contact"],0)

    def test_contact_watch_detects_touch_and_release_without_repeated_pause(self):
        watch = ContactWatch()
        empty = {"diagnostics": {}}
        touch = {"diagnostics": {"hand_contact_bodies": ["finger"]}}
        self.assertIsNone(watch.update(empty,0))
        self.assertEqual(watch.update(touch,.1),"contact_or_insertion_changed")
        self.assertIsNone(watch.update(touch,.2))
        self.assertIsNone(watch.update(empty,.21))
        self.assertEqual(watch.update(touch,.5),"contact_or_insertion_changed")

    def test_grasp_landmark_preserves_measured_pose_and_object_context(self):
        memory = GraspMemory()
        state = {"time_s": .2, "object_root_state": [[1,2,3]]}
        obs = {"wrist_position": [0,0,0], "wrist_quaternion_wxyz": [1,0,0,0], "finger_positions": [0]*20}
        memory.observe(state,obs,{"diagnostics": {}},0)
        memory.begin_segment(obs)
        memory.observe(state,obs,{"diagnostics": {"hand_contact_bodies": ["finger"]}},1)
        obs["wrist_position"][0] = 99
        saved = memory.packet()["landmarks"][0]
        self.assertEqual(saved["observation"]["wrist_position"],[0,0,0])
        self.assertEqual(saved["object_root_state"],[[1,2,3]])
        self.assertIsNotNone(saved["approach_from"])
        self.assertEqual(saved["segment_start"]["wrist_position"],[0,0,0])
        memory.landmarks[0]["decision_id"] = "new_edit"
        memory.bind_motion_version("new_edit",2)
        self.assertEqual(memory.packet()["landmarks"][0]["motion_version"],2)

    def test_transient_contact_is_retained_without_claiming_sustained_grasp(self):
        evidence = SegmentEvidence()
        evidence.update({"diagnostics": {"hand_contact_bodies": ["finger"],
            "ring_finger_matches": {"top": ["finger"]}, "clearance_m": .02}}, .3)
        evidence.update({"diagnostics": {"hand_contact_bodies": [],
            "ring_finger_matches": {}, "clearance_m": -.001}}, .01)
        result = evidence.packet()
        self.assertEqual(result["measured_control_steps"], 2)
        self.assertEqual(result["hand_contact_control_steps"], 1)
        self.assertEqual(result["hand_contact_bodies_seen"], ["finger"])
        self.assertEqual(result["ring_matches_seen"], ["top"])
        self.assertEqual(result["peak_clearance_m"], .02)
        self.assertEqual(result["peak_joint_tracking_error_rad"], .3)
        self.assertIn("not proof", result["limitation"])

    def test_progress_is_advisory_and_smaller_tracking_error_is_not_grasp_progress(self):
        progress = ProgressMonitor(3)
        for error in (.2,.1,.01):
            progress.update(dict(executed_steps=180, actual_joint_tracking_error_max_rad=error,
                task_evaluation=dict(success=False, completed_cycles=0, diagnostics={})))
        self.assertTrue(progress.packet()["strategy_change_recommended"])
        self.assertTrue(progress.packet()["advisory_only"])
        progress.update(dict(executed_steps=180, task_evaluation=dict(success=False, completed_cycles=0,
            diagnostics={"hand_contact_bodies":["right_finger1_link4"]})))
        self.assertFalse(progress.packet()["strategy_change_recommended"])

    def test_zero_execution_requests_do_not_invent_physical_progress(self):
        progress = ProgressMonitor()
        for _ in range(2):progress.update(dict(executed_steps=0, status="rejected"))
        self.assertEqual(progress.packet()["stagnant_executed_segments"],0)
        self.assertTrue(progress.packet()["strategy_change_recommended"])

    def test_ring_world_geometry_uses_current_measured_pose(self):
        probe = {"rings":[dict(body="top", center_local_m=[.01,0,0], center_world_m=[999,999,999])]}
        state = dict(time_s=2., object_body_names=["top"], object_body_pos=[[1,2,3]],
            object_body_quat=[[np.sqrt(.5),0,0,np.sqrt(.5)]],
            robot_body_names=["root","right_finger1_link4"], robot_body_pos=[[0,0,0],[1,2.01,3]])
        transformed = current_ring_geometry(probe,state)
        np.testing.assert_allclose(transformed["rings"][0]["center_world_m"],[1,2.01,3])
        self.assertIn("not_calibrated_fingertip", transformed["rings"][0]["finger_link_proxies"][0]["kind"])
        self.assertEqual(probe["rings"][0]["center_world_m"],[999,999,999])

    def test_memory_rejects_paths_outside_workspace(self):
        with self.assertRaises(ValueError):load_trial_memory(["/etc"], ROOT)

    def test_actual_previous_attempts_supply_numeric_failed_grasp_evidence(self):
        config = load_config(ROOT/"configs/astra_closed_loop_round3.json", live=True)
        memory = config["loaded_trial_memory"]
        self.assertEqual(len(memory["trials"]),3)
        self.assertTrue(all(not trial["success"] for trial in memory["trials"]))
        self.assertEqual(sum(t["receipt"].get("executed_steps",0)>0
            for trial in memory["trials"] for t in trial["transitions"]),9)
        first = next(t for t in memory["trials"][-1]["transitions"] if t["receipt"].get("executed_steps"))
        fingers = first["executed_response"]["fingers"]
        index = fingers["names"].index("right_finger1_joint1")
        self.assertAlmostEqual(fingers["commanded_end_rad"][index], .25, places=6)
        self.assertAlmostEqual(fingers["measured_end_rad"][index], .0475, places=5)
        self.assertAlmostEqual(fingers["error_actual_minus_command_rad"][index], -.2025, places=5)
        self.assertIsNone(config["budget"]["max_calls"])
        self.assertEqual(config["model"],DEFAULT_MODEL)
        self.assertEqual(config["unconfigured_budget_fields"],[])

    def test_actual_reference_can_be_slowed_without_renderer_or_dynamics(self):
        from astra_baseline import load_baseline
        from astra_scene import SceneBridge
        config = load_config(ROOT/"configs/astra_closed_loop_round3.json")
        state = load_baseline(config["reference"],config["baseline_physics"])["snapshots"][0]
        scene = SceneBridge(config["reference"], config["motion_limits"])
        session = MotionSession(scene.reference, scene.motion_limits(), "cpu-slow")
        wrist = state["robot_body_names"].index("root")
        finger_order = [state["robot_joint_names"].index(name) for name in scene.reference.finger_names]
        observation = dict(episode_id="cpu-slow", observation_id="initial", step_id=0, actual_time_s=0.,
            wrist_position=state["robot_body_pos"][wrist], wrist_quaternion_wxyz=state["robot_body_quat"][wrist],
            finger_positions=[state["robot_joint_pos"][j] for j in finger_order])
        decision = {key:None for key in decision_json_schema()["required"]}
        decision.update(decision_id="slow-original", episode_id="cpu-slow", observation_id="initial", step_id=0,
            trajectory_version=0, action="keep", reason="CPU check", expected_effect="slower reference",
            duration_s=6., transition_s=1., reference_end_s=.5, execute_steps=180)
        with patch.object(scene.mujoco,"Renderer",side_effect=AssertionError("renderer forbidden")), \
                patch.object(scene.mujoco,"mj_step",side_effect=AssertionError("physics forbidden")):
            candidate = session.prepare(decision, observation)
            solution = scene.solve_segment(candidate,state)
        self.assertEqual(solution["joint_positions"].shape,(720,49))
        self.assertAlmostEqual(candidate.reference_times_s[-1],.5)
        self.assertTrue(candidate.receipt["retimed"])


if __name__ == "__main__":
    unittest.main()
