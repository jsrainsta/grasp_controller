import unittest
from unittest.mock import Mock
import numpy as np
from vla_bottle30 import correction, route_bottle


class BottleTests(unittest.TestCase):
    def test_preserve_boxes(self):
        t = Mock(report={})
        for phrase in ["拿右边的药盒", "请抓红什么软膏", "拿阿昔洛伟乳膏"]:
            t.instruction = phrase
            self.assertFalse(route_bottle(t))
        t.worker.query.assert_not_called()

    def test_close_requires_height_and_center(self):
        a = dict(delta_mm=[0, 0, -6], close_score=.98)
        self.assertIsNone(correction(a, np.zeros(2), 20, False))
        self.assertIsNotNone(correction(a, np.zeros(2), 40, False))
        with self.assertRaises(ValueError):
            correction(a, np.array([6, 1]), 20, False)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            correction(dict(delta_mm=[0, 0, np.nan], close_score=1), np.zeros(2), 20, True)

    def test_near(self):
        a = dict(delta_mm=[1, 2, -25], close_score=.05)
        np.testing.assert_allclose(correction(a, np.zeros(2), 36, False), [1, 2, -16])
        np.testing.assert_allclose(correction(a, np.zeros(2), 36, True), [1, 2, -25])
