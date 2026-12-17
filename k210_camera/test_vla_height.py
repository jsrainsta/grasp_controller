from unittest import TestCase
from unittest.mock import Mock
from vla_v11_trial import Trial

class Height(TestCase):
    def setUp(self):
        self.t = Trial.__new__(Trial)
        self.t.reference_z = -4.38
        self.t.support = None
        self.t.scene = {"measurement":"box_geometry_v1","cost":0.8}
        self.t.save = Mock()
        self.t.log_tcp = Mock()
        self.t.preview = False
        self.t.report = {}
        self.img = dict(stage="identify_again",image="image.jpg")

    def test_measured_after_retake(self):
        self.t.accept_height(self.img, {}, -4.62)
        self.assertEqual(self.t.support, -4.62)
        self.assertAlmostEqual(self.t.report["support_delta_mm"], -2.4)
        detail=self.t.report["height_measurement"]
        self.assertEqual((detail["source"],detail["deviation_mm"],detail["absolute_deviation_mm"]),("补拍",-2.4,2.4))
        self.t.log_tcp.assert_called_once()

    def test_bad_edges_logged_without_adoption(self):
        self.t.scene["cost"]=1.6
        with self.assertRaisesRegex(ValueError,"盒边"):
            self.t.accept_height(self.img, {}, -4.1)
        self.assertEqual(self.t.report["height_measurement"]["deviation_mm"],2.8)
        self.assertIsNone(self.t.support)

    def test_lookup_uses_new_measurement_only(self):
        self.t.report["support_before_lookup_cm"]=-4.38
        self.t.accept_height(self.img, {}, -5.10634)
        self.assertEqual(self.t.support, -5.10634)
        self.assertIsNone(self.t.report["support_delta_mm"])
        self.t.scene["cost"]=2.5
        with self.assertRaisesRegex(ValueError,"盒边"):
            self.t.accept_height(self.img, {}, -5.10634)

    def test_boundary(self):
        self.t.accept_height(self.img, {}, -5.08)
        self.assertEqual(self.t.support, -5.08)

    def test_other_table(self):
        with self.assertRaisesRegex(ValueError,"7 mm"):
            self.t.accept_height(self.img, {}, -8.38)
        self.assertIsNone(self.t.support)

    def test_stale_worker(self):
        self.t.scene = {}
        with self.assertRaisesRegex(ValueError,"重启"):
            self.t.accept_height(self.img, {}, -4.38)

    def test_no_reference(self):
        with self.assertRaises(ValueError):
            self.t.reference_z = None
            self.t.accept_height(self.img, {}, -4.38)
        self.t.preview = True
        self.t.accept_height(self.img, {}, -4.55)
        self.assertTrue(self.t.report["estimated_support_only"])
