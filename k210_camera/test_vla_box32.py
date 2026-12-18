from unittest import TestCase
from unittest.mock import Mock
from vla_v11_trial import ROOT,Trial
from vla_versions import WORKER_VERSIONS


class Box32(TestCase):
    def trial(self,z):
        t=Trial(dict(arm_url="",vla_version="3.2",vla_raw=True,vla_support_z_cm=z,
                     motion_profile=str(ROOT/"grasp_motion_fixed_placement_trial.json")),
                None,"请把红霉素软膏夹起来",preview=True,worker_factory=lambda _:Mock())
        t.save=Mock()
        t.limits=Mock(return_value={i:(125,875) for i in range(3,7)})
        return t

    def test_both_directions_and_tables(self):
        for z in (-4.38,-5.38):
            for action,motion,joints in [
                    ("LOOK_UP",[8,0.,2.5],[375,497,172,125,409,497]),
                    ("LOOK_DOWN",[-3,1.83,.5],[375,498,171,127,411,496])]:
                with self.subTest(z=z,action=action):
                    t=self.trial(z)
                    state=dict(joint_median=dict(zip("123456",joints)))
                    plan=t.observation_path(state,dict(action=action,motion=motion))
                    self.assertGreater(plan["predicted_delta_cm"][2],0)
                    self.assertGreaterEqual(plan["nominal_minimum_tcp_height_cm"],min(plan["start_clearance_cm"],1.9))

    def test_retake_height_logic(self):
        for bottle in (False,True):
            for z in (-4.38,-5.38):
                t=self.trial(z)
                self.assertTrue(t.visual_level)
                self.assertFalse(t.use_board)
                t.log_tcp=Mock()
                t.scene=dict(cost=.8,measurement="cap_geometry_v1" if bottle else "box_geometry_v1")
                t.report["bottle"]=bottle
                f=dict(stage="identify_again",image="mock")
                with self.assertRaisesRegex(ValueError,"7 mm"):
                    t.accept_height(f,{},z-.8)
                t.report["support_before_lookup_cm"]=z
                t.accept_height(f,{},z-.8)
                self.assertEqual(t.support,z-.8)

    def test_closure_uses_model_and_pose_only(self):
        from unittest.mock import patch
        for raw in (False,True):
            t=self.trial(-4.38)
            t.raw=raw
            t.support=-4.475656
            t.scene={}
            t.first_label=('unused',[])
            joints=dict(zip("123456",[375,498,153,308,633,490]))
            frame=dict(image="unused",state=list(joints.values()),tcp_estimate=dict(height_mm=14.85))
            t.observe=Mock(return_value=(frame,dict(joint_median=joints)))
            t.worker.query.return_value=dict(phase="ready_for_closure_check",close_score=.9936,
                                             candidate="smolvla_direct23")
            t.lift=Mock()
            grounding=Mock()
            target=dict(id="hydrocortisone_butyrate",dimensions_cm=[12.,3.3,2.4])
            with patch("vla_label21.label_match",side_effect=AssertionError):
                t.grasp(None,grounding,target)
                grounding.select.assert_not_called()
                t.lift.assert_called_once()
                self.assertEqual(frame["closure_basis"]["policy"],"vla_and_pose")
                point,pitch=t.pose(joints)
                for pose in ((point,0), (point+[0,0,5],pitch)):
                    with patch.object(t,"pose",return_value=pose), self.assertRaisesRegex(ValueError,"接触区间"):
                        t.grasp(None,grounding,target)
                t.lift.assert_called_once()

    def test_versions_remain_separate(self):
        for v in ("3.0","3.1","3.2"):
            self.assertEqual(WORKER_VERSIONS[v],v)

    def test_first_descent_uses_hover_feedback(self):
        t=self.trial(-4.38)
        t.support=-4.50703
        j=dict(zip("123456",[377,498,146,353,626,535]))
        s=dict(joint_median=j)
        a=dict(phase="descend_small_step",delta_mm=[-2.21,1.44,-6.18])
        region=dict(tcp_height_target_cm=2.)
        check=dict(positions=j,errors={"5":5})
        t.report["commands"]=[dict(purpose="pre_approach",readback_checks=[check])]
        plan=t.near_motion(s,a,region)
        self.assertEqual(plan["observed_joint_bias_used"],{"5":5})
        self.assertGreater(plan["zero_bias_height_mm"],plan["expected_height_mm"])
        self.assertGreaterEqual(plan["nominal_minimum_tcp_height_cm"],1.)
        check["errors"]["5"]=-1
        self.assertFalse(t.near_motion(s,a,region)["observed_joint_bias_used"])

    def test_lift_rechecks_without_resending(self):
        from unittest.mock import patch
        t=self.trial(-4.38)
        t.support=-4.38
        j=dict(zip("123456",[493,497,156,309,622,540]))
        t.sender=Mock(return_value=dict(task=dict(status="reached",acceptance=dict(joint_position_tolerances={"5":15}))))
        t.read=Mock(return_value=dict(joint_median=j))
        goal={k:j[k] for k in "3456"}
        goal["5"]-=12
        with patch("vla_v11_trial.time.sleep"):
            t.move(goal,dict(joint_median={**j,"5":635}),"lift")
            self.assertEqual(t.read.call_count,2)
            self.assertEqual(t.sender.call_count,1)
            with self.assertRaisesRegex(RuntimeError,"试提"):
                t.move(goal,dict(joint_median=j),"lift")
