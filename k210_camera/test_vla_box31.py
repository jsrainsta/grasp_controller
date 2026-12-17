"""Offline tests. No serial device, model service or arm required."""
from unittest import TestCase
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

from grasp_controller import resolve_port
from vla_label21 import visible_sides31
from vla_v11_trial import ROOT, Trial


class Box31(TestCase):
    def setUp(self):
        cfg = dict(arm_url="", vla_version="3.1", vla_raw=True,
                   motion_profile=str(ROOT/"grasp_motion_fixed_placement_trial.json"),
                   fallback_motion_profile=str(ROOT/"grasp_motion_far_placement_trial.json"))
        self.t = Trial(cfg, None, "夹取红霉素软膏", preview=True, worker_factory=Mock)
        self.t.save = Mock()
        self.t.limits = Mock(return_value={i:(125,875) for i in range(3,7)})

    def test_far_hover(self):
        t = self.t
        t.box_top = np.array([25.05614,-5.60438,-2.07838])
        t.scene = dict(axis=[.99999048,-.0043633,0])
        state = dict(joint_median=dict(zip("123456",[375,497,166,147,389,496])))
        goal = np.array([242.029,-55.451,8.580,-51.562])
        self.assertTrue(t.hover_paths(goal,state,dict(dimensions_cm=[10.5,3.4,2.5])))
        self.assertEqual(t.report["hover_axis_adjustment_mm"],-4)
        self.assertAlmostEqual(t.report["hover_execution_xyz_cm"][2],.858)

    def test_overshoot_keeps_model_target_and_floor(self):
        t = self.t
        t.support = -4.91737
        joints = dict(zip("123456",[384,497,160,359,663,484]))
        state = dict(joint_median=joints)
        step = dict(phase="descend_small_step",delta_mm=[.64439,2.01512,-7.17973])
        region = dict(tcp_height_target_cm=1.9)
        original = t.near_motion(state,step,region)
        for purpose,a,b in [("pre_approach",-6,4),("near_correction",-4,12)]:
            check = dict(positions=joints,errors={"4":a,"5":b})
            t.report["commands"].append(dict(purpose=purpose,readback_checks=[check]))
        result = t.near_motion(state,step,region)
        self.assertEqual(result["expected_joint_positions"],original["targets"])
        self.assertEqual(result["observed_joint_bias_used"],{"4":-4,"5":4})
        self.assertGreaterEqual(result["nominal_minimum_tcp_height_cm"],1)
        self.assertGreater(result["zero_bias_height_mm"],19)
        self.assertLess(result["zero_bias_height_mm"],24.6)
        t.report["commands"][0]["readback_checks"][0]["errors"]={"4":5,"5":-3}
        self.assertFalse(t.descent_bias(joints))

    def test_visible_sides_require_print_and_two_views(self):
        match=dict(count=20,fraction=.5,scale=1.7,span=[61,123],
                   center=[360,460],print_x=[289,320,346])
        f=dict(image="mock",print_match=match)
        detector=Mock()
        detector.detect.return_value=(np.array([[253,230,255,440],[403,234,422,436]]),)
        with patch("vla_label21.np.fromfile"), patch("vla_label21.cv2.imdecode",
                return_value=np.zeros((480,640))), patch("vla_label21.cv2.createLineSegmentDetector",
                return_value=detector):
            self.assertTrue(visible_sides31([f,f]))
            self.assertFalse(visible_sides31([{},f]))
            detector.detect.return_value=(np.array([[253,230,255,440]]),)
            self.assertFalse(visible_sides31([f,f]))

    def test_unknown_never_retries_move(self):
        t=self.t
        t.sender=Mock(side_effect=[dict(task=dict(status="outcome_unknown")),
                                   dict(last_error=dict(code="communication_timeout"))])
        with self.assertRaisesRegex(RuntimeError,"communication_timeout"):
            t.move({"3":180},{},"near_correction")
        self.assertEqual([c.args[1] for c in t.sender.call_args_list],["move","status"])

    def test_serial_detection(self):
        port=SimpleNamespace(device="COM4",description="CH340")
        with patch("serial.tools.list_ports.comports",side_effect=[[],[port],[port,port]]), patch("time.sleep"):
            self.assertEqual(resolve_port("auto"),"COM4")
            with self.assertRaisesRegex(ValueError,"多个"):
                resolve_port("auto")
