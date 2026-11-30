"""Keep JPEG corruption checks when reusing the isolated decoder."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

import jpeg_integrity


class JpegIntegrityTests(unittest.TestCase):
    def test_native_decode_warning_is_not_lost_or_reused(self):
        image = np.random.default_rng(1).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        encoded, data = cv2.imencode(".jpg", image)
        self.assertTrue(encoded)
        clean = data.tobytes()
        self.addCleanup(jpeg_integrity._close_decoder)
        with TemporaryDirectory() as directory:
            good_photo = Path(directory) / "good.jpg"
            good_photo.write_bytes(clean)
            truncated_photo = Path(directory) / "truncated.jpg"
            truncated_photo.write_bytes(clean[:3 * len(clean) // 4] + b"\xff\xd9")

            self.assertTrue(jpeg_integrity.check_jpeg(good_photo)["valid"])
            worker = jpeg_integrity._decoder
            rejected = jpeg_integrity.check_jpeg(truncated_photo)
            self.assertFalse(rejected["valid"])
            self.assertEqual(rejected["reason"], "decoder_reported_error_or_warning")
            self.assertTrue(rejected["diagnostic"])
            self.assertTrue(jpeg_integrity.check_jpeg(good_photo)["valid"])
            self.assertIs(jpeg_integrity._decoder, worker)
