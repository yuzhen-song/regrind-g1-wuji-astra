"""Synthetic CPU-only checks. Run with workspace Python and -B."""
import copy
import unittest

import numpy as np

from astra_motion import (
    MotionError, MotionLimits, MotionReference, MotionSession,
    PreparedSegment, decision_json_schema,
)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.dt = .05
        self.ref = MotionReference(np.zeros((41,3)), np.tile([1.,0.,0.,0.],(41,1)),
                                   np.zeros((41,20)), tuple(f"finger_{i}" for i in range(20)), self.dt)
        self.limits = MotionLimits(-np.ones(20),np.ones(20),np.full(20,2.),
                                   -np.ones(3),np.ones(3),1.,4.)
        self.session = MotionSession(self.ref,self.limits,"episode")
        self.obs = dict(episode_id="episode",observation_id="obs0",step_id=0,actual_time_s=12.,
                        wrist_position=[0.,0.,0.],wrist_quaternion_wxyz=[1.,0.,0.,0.],finger_positions=[0.]*20)

    def decision(self, action="keep", **changes):
        d = {key:None for key in decision_json_schema()["required"]}
        d.update(decision_id="decision0",episode_id="episode",observation_id="obs0",step_id=0,
                 trajectory_version=0,action=action,reason="synthetic check",expected_effect="bounded motion")
        if action in ("keep","edit"):
            d.update(duration_s=.4,transition_s=.2,execute_steps=8)
        if action in ("replace","insert"):
            d.update(duration_s=.4,execute_steps=8,keyframes=[dict(t_s=.4,position_world_m=[.1,0.,0.],
                  quaternion_wxyz=[1.,0.,0.,0.],finger_positions_rad=[.1]*20)])
        if action == "replace":
            d["reference_end_s"] = .8
        d.update(changes)
        return d

    def final(self, candidate, count):
        if count == 0:
            return copy.deepcopy(self.obs)
        return dict(episode_id="episode",observation_id="obs1",step_id=count,
                    actual_time_s=12.+count*self.dt,wrist_position=candidate.positions[count-1].tolist(),
                    wrist_quaternion_wxyz=candidate.quaternions_wxyz[count-1].tolist(),
                    finger_positions=candidate.finger_positions[count-1].tolist())

    def test_partial_commit_separates_times_and_preserves_reference(self):
        original = self.ref.positions.copy()
        c = self.session.prepare(self.decision("edit",delta_position_world_m=[.1,0,0]),self.obs)
        self.assertIsInstance(c,PreparedSegment)
        self.assertAlmostEqual(c.positions[-1,0],.1)
        receipt = self.session.commit(c.candidate_id,3,self.final(c,3))
        self.assertAlmostEqual(receipt["actual_time_s"],12.15)
        self.assertAlmostEqual(receipt["candidate_time_s"],.15)
        self.assertAlmostEqual(receipt["reference_time_s"],.15)
        self.assertEqual(receipt["discarded_suffix_steps"],5)
        np.testing.assert_array_equal(self.ref.positions,original)
        with self.assertRaises(ValueError):
            self.ref.positions.flags.writeable = True
        with self.assertRaises(MotionError):
            self.session.commit(c.candidate_id,3,self.final(c,3))

    def test_keep_joins_measured_state(self):
        self.obs["wrist_position"] = [.05,0,0]
        self.obs["finger_positions"] = [.1]*20
        c = self.session.prepare(self.decision(),self.obs)
        self.assertGreater(c.positions[0,0],0)
        self.assertLess(c.positions[0,0],.05)
        self.assertGreater(c.finger_positions[0,0],0)
        np.testing.assert_allclose(c.positions[-1],[0,0,0])

    def test_edit_persists_and_can_revert_without_rewinding_physics(self):
        c = self.session.prepare(self.decision("edit",delta_position_world_m=[.1,0,0]),self.obs)
        end = self.final(c,8)
        self.session.commit(c.candidate_id,8,end)
        self.assertEqual(self.session.working_motion()["current_version"],1)
        self.assertEqual(self.session.working_motion()["version_details"][1]["parent"],0)
        np.testing.assert_allclose(self.session.reference.positions[:,0],.1)
        d = self.decision(decision_id="next", observation_id="obs1",step_id=8,trajectory_version=1)
        keep = self.session.prepare(d,end)
        np.testing.assert_allclose(keep.positions[-1],[.1,0,0])
        self.session.commit(keep.candidate_id,0,end)
        d.update(decision_id="revert", motion_base_version=0)
        back = self.session.prepare(d,end)
        np.testing.assert_allclose(back.positions[-1],[0,0,0])
        final = dict(end,observation_id="obs2",step_id=16,actual_time_s=12.8,
                     wrist_position=back.positions[-1].tolist())
        self.session.commit(back.candidate_id,8,final)
        self.assertAlmostEqual(self.session.actual_time_s,12.8)
        np.testing.assert_allclose(self.session.reference.positions,0)

    def test_unexecuted_edit_does_not_change_saved_motion(self):
        c = self.session.prepare(self.decision("edit",delta_position_world_m=[.1,0,0]),self.obs)
        self.session.commit(c.candidate_id,0,self.obs)
        self.assertEqual(len(self.session.motion_versions),1)
        np.testing.assert_allclose(self.session.reference.positions,0)

    def test_global_edit_cannot_poison_an_unseen_future_interval(self):
        fingers = self.ref.finger_positions.copy()
        fingers[-1] = .95
        reference = MotionReference(self.ref.positions,self.ref.quaternions_wxyz,fingers,self.ref.finger_names,self.dt)
        session = MotionSession(reference,self.limits,"episode")
        with self.assertRaisesRegex(MotionError,"another template interval"):
            session.prepare(self.decision("edit",finger_delta_rad=[.1]*20),self.obs)
        self.assertEqual(len(session.motion_versions),1)

    def test_temporary_insert_cannot_silently_revert_working_motion(self):
        with self.assertRaisesRegex(MotionError,"must be null"):
            self.session.prepare(self.decision("insert",motion_base_version=0),self.obs)

    def test_replacement_persists_planned_interval_only(self):
        c = self.session.prepare(self.decision("replace"),self.obs)
        self.session.commit(c.candidate_id,3,self.final(c,3))
        self.assertEqual(len(self.session.motion_versions),2)
        np.testing.assert_allclose(self.session.reference.sample([.8])[0],[[.1,0,0]])
        np.testing.assert_allclose(self.session.reference.sample([1.])[0],[[0,0,0]])
        self.assertAlmostEqual(self.session.reference_time_s,.3)

    def test_micro_limit_error_preserves_measurement_and_bounds_commands(self):
        self.obs["finger_positions"]=[-1.000004]*20
        raw=copy.deepcopy(self.obs)
        d=self.decision("insert",keyframes=[dict(t_s=.4,position_world_m=[0.,0.,0.],
            quaternion_wxyz=[1.,0.,0.,0.],finger_positions_rad=[-1.000004]*20)])
        c=self.session.prepare(d,self.obs)
        self.assertEqual(self.obs,raw)
        self.assertTrue(c.receipt["clipped"])
        self.assertAlmostEqual(c.receipt["numerical_finger_projection_max_rad"],.000004)
        np.testing.assert_allclose(c.finger_positions,-1.)
        self.obs["finger_positions"]=[-1.00002]*20
        with self.assertRaises(MotionError):
            MotionSession(self.ref,self.limits,"episode").prepare(d,self.obs)

    def test_world_rotation_is_composed_not_added(self):
        s = np.sqrt(.5)
        q = np.tile([s,s,0.,0.],(41,1))
        ref = MotionReference(self.ref.positions,q,self.ref.finger_positions,self.ref.finger_names,self.dt)
        session = MotionSession(ref,self.limits,"episode")
        self.obs["wrist_quaternion_wxyz"] = [s,s,0,0]
        c = session.prepare(self.decision("edit",delta_rotation_world_rotvec_rad=[0,0,.2]),self.obs)
        # Rot(z)*Rot(x) has a positive y term; reversed composition has negative y.
        expected = np.array([s*np.cos(.1),s*np.cos(.1),s*np.sin(.1),s*np.sin(.1)])
        np.testing.assert_allclose(c.quaternions_wxyz[-1],expected,atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(c.quaternions_wxyz,axis=1),1.)

    def test_insert_pauses_reference_and_replace_maps_prefix(self):
        c = self.session.prepare(self.decision("insert"),self.obs)
        r = self.session.commit(c.candidate_id,4,self.final(c,4))
        self.assertEqual(r["reference_time_s"],0)
        session = MotionSession(self.ref,self.limits,"episode")
        c = session.prepare(self.decision("replace"),self.obs)
        r = session.commit(c.candidate_id,4,self.final(c,4))
        self.assertAlmostEqual(r["reference_time_s"],.4)
        self.assertAlmostEqual(r["candidate_time_s"],.2)

    def test_no_missing_channel_defaults(self):
        d = self.decision("insert")
        del d["keyframes"][0]["finger_positions_rad"]
        with self.assertRaisesRegex(MotionError,"exactly"):
            self.session.prepare(d,self.obs)
        d = self.decision()
        del d["finger_delta_rad"]
        with self.assertRaisesRegex(MotionError,"fields"):
            self.session.prepare(d,self.obs)

    def test_joint_workspace_and_speed_violations_reject_without_commit(self):
        for change, text in [({"finger_delta_rad":[2.]*20},"joint limits"),
                             ({"delta_position_world_m":[2.,0,0]},"workspace"),
                             ({"delta_position_world_m":[.5,0,0]},"linear speed"),
                             ({"delta_rotation_world_rotvec_rad":[0,0,2.]},"angular speed"),
                             ({"finger_delta_rad":[.8]*20},"finger speed")]:
            with self.subTest(change=change), self.assertRaisesRegex(MotionError,text):
                self.session.prepare(self.decision("edit",**change),self.obs)
            self.assertEqual(self.session.trajectory_version,0)
            self.assertEqual(self.session.reference_time_s,0)

    def test_between_sample_keyframe_excursion_rejected(self):
        d = self.decision("insert")
        d["keyframes"].insert(0,dict(t_s=.001,position_world_m=[.1,0,0],
                    quaternion_wxyz=[1,0,0,0],finger_positions_rad=[0.]*20))
        with self.assertRaisesRegex(MotionError,"linear speed"):
            self.session.prepare(d,self.obs)

    def test_versions_ids_and_commit_measurement_are_checked(self):
        for change in ({"episode_id":"other"},{"observation_id":"old"},
                       {"step_id":1},{"trajectory_version":1}):
            with self.subTest(change=change),self.assertRaises(MotionError):
                self.session.prepare(self.decision(**change),self.obs)
        c = self.session.prepare(self.decision(),self.obs)
        with self.assertRaisesRegex(MotionError,"pending"):
            self.session.prepare(self.decision(decision_id="other"),self.obs)
        bad = self.final(c,2); bad["actual_time_s"] += .1
        with self.assertRaisesRegex(MotionError,"physical time"):
            self.session.commit(c.candidate_id,2,bad)
        final = self.final(c,2)
        self.session.commit(c.candidate_id,2,final)
        duplicate = self.decision(observation_id="obs1",step_id=2,trajectory_version=1)
        with self.assertRaisesRegex(MotionError,"duplicate"):
            self.session.prepare(duplicate,final)
        bad = copy.deepcopy(final); bad["wrist_position"] = [.1,0,0]
        with self.assertRaisesRegex(MotionError,"last committed"):
            self.session.prepare(self.decision(decision_id="new"),bad)

    def test_zero_execution_is_explicit_and_does_not_advance(self):
        c = self.session.prepare(self.decision(),self.obs)
        receipt = self.session.commit(c.candidate_id,0,self.obs)
        self.assertEqual(receipt["trajectory_version"],0)
        self.assertEqual(receipt["actual_time_s"],12.)
        with self.assertRaisesRegex(MotionError,"duplicate"):
            self.session.prepare(self.decision(),self.obs)

    def test_evidence_and_stop_never_generate_motion(self):
        receipt = self.session.prepare(self.decision("request_evidence",evidence_request="close view"),self.obs)
        self.assertEqual(receipt["executed_steps"],0)
        receipt = self.session.prepare(self.decision("stop",decision_id="stop1"),self.obs)
        self.assertEqual(receipt["status"],"stop")
        with self.assertRaisesRegex(MotionError,"stopped"):
            self.session.prepare(self.decision(decision_id="new"),self.obs)

    def test_invalid_numeric_and_reference_inputs(self):
        for changes in ({"delta_position_world_m":[float("nan"),0,0]},
                        {"delta_position_world_m":[True,0,0]},
                        {"delta_position_world_m":["0.1",0,0]},
                        {"duration_s":.041}, {"duration_s":float("inf")},
                        {"execute_steps":True}, {"execute_steps":10},
                        {"transition_s":0}):
            with self.subTest(changes=changes),self.assertRaises(MotionError):
                self.session.prepare(self.decision("edit",delta_rotation_world_rotvec_rad=[0,0,.1],**changes),self.obs)
        d = self.decision("insert")
        d["keyframes"][0]["quaternion_wxyz"] = [2,0,0,0]
        with self.assertRaisesRegex(MotionError,"unit norm"):
            self.session.prepare(d,self.obs)
        d = self.decision("replace",reference_end_s=3.)
        with self.assertRaisesRegex(MotionError,"reference_end_s"):
            self.session.prepare(d,self.obs)

    def test_quaternion_sign_does_not_introduce_spin(self):
        d = self.decision("insert")
        d["keyframes"][0]["quaternion_wxyz"] = [-1,0,0,0]
        c = self.session.prepare(d,self.obs)
        np.testing.assert_allclose(np.abs(c.quaternions_wxyz[:,0]),1.)


if __name__ == "__main__":
    unittest.main()
