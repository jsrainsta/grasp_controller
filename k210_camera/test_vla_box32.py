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

    def test_versions_remain_separate(self):
        for v in ("3.0","3.1","3.2"):
            self.assertEqual(WORKER_VERSIONS[v],v)
