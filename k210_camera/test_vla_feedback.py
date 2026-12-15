import unittest
from io import StringIO
from unittest.mock import Mock, patch
from vla_v11_trial import Trial


def reading(fifth):
    return dict(joint_median=dict.fromkeys("12346",500) | {"5":fifth},
                joint_span={"5":1},joint_mad={"5":0})


@patch("vla_v11_trial.time.sleep")
class FeedbackTests(unittest.TestCase):
    def setUp(self):
        t=self.t=Trial.__new__(Trial)
        t.arm_url=""
        t.report=dict(commands=[],observations=[])
        t.use_board=False
        t.support=-4.38
        t.pose=Mock(return_value=([15.945,-1.383,-3.41],-74.88))
        t.boardless21=True
        t.save=Mock()
        t.limits=Mock(return_value={5:(0,1000)})
        self.task=dict(status="reached",acceptance=dict(joint_position_tolerances={"5":15}))
        t.sender=Mock(return_value=dict(task=self.task))
        t.reader=Mock()

    def test_fifth_override(self,_):
        self.t.reader.return_value=reading(598)
        self.t.move({"5":585},{},"near_correction")
        self.t.reader.assert_called_once()
        estimate=self.t.report["commands"][0]["readback_checks"][0]["tcp_estimate"]
        self.assertAlmostEqual(estimate["height_mm"],9.7)
        self.assertAlmostEqual(estimate["base_xyz_mm"][2],-34.1)

    def test_relative_error_keeps_negative_height(self,_):
        self.t.box_top=[18.,-1.5,-2.]
        for h,z in [(55.4,3.54),(20.,0.),(8.29,-1.171)]:
            frame={"tcp_estimate":{"base_xyz_mm":[179.,-13.,h-43.8],"height_mm":h}}
            with patch("sys.stderr",new_callable=StringIO) as output:
                self.t.print_visual_step(frame,0,{"tcp_height_target_cm":2.})
            self.assertIn(f"视觉步 0 TCP距支撑面cm： {h/10:.2f} 目标误差估算cm： [0.10, -0.20, {z:.2f}]",output.getvalue())
            self.assertAlmostEqual(frame["tcp_estimate"]["target_error_cm"][2],z)

    def test_missing_override_rechecks_without_moving(self,_):
        self.task.pop("acceptance")
        self.t.reader.side_effect=[reading(598),reading(594)]
        self.t.move({"5":585},{},"near_correction")
        self.t.sender.assert_called_once()
        self.assertEqual(len(self.t.report["commands"][0]["readback_checks"]),2)

    def test_persistent_error(self,_):
        self.t.reader.return_value=reading(601)
        with self.assertRaisesRegex(RuntimeError,"5号目标 585，回读 601"):
            self.t.move({"5":585},{},"near_correction")
        self.assertEqual(self.t.reader.call_count,2)
        self.t.sender.assert_called_once()

    def test_capture_retry(self,_):
        camera=Mock()
        camera.capture.return_value=dict(status="captured",image_path="sample.jpg")
        self.t.reader.side_effect=list(map(reading,[598,593,593,594]))
        with patch("vla_v11_trial.check_jpeg",return_value={"valid":True}):
            self.t.observe(camera,"near")
        self.assertEqual(camera.capture.call_count,2)
        self.assertEqual(len(self.t.report["observations"]),1)
        self.assertEqual(len(self.t.report["rejected_observations"]),1)
        self.t.sender.assert_not_called()
