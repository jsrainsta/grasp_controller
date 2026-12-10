"""Regression cases for the V1.15 first-frame selector."""
import unittest

from PIL import Image
from vla_grounding_v115 import resolve


class Version115GroundingTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (640, 480), "white")
        self.boxes = [[30, 60, 230, 320], [380, 60, 620, 320], [240, 100, 350, 320]]
        for box, color in zip(self.boxes, ("red", "blue", "white")):
            self.image.paste(color, tuple(box))
        self.lines = []
        for name, (x, y, _, _) in zip(
                ("红霉素软膏", "阿昔洛韦乳膏", "丁酸氢化可的松乳膏"), self.boxes):
            self.lines.append({"text": name, "confidence": .99,
                               "polygon": [[x+5,y+5], [x+50,y+5], [x+50,y+20], [x+5,y+20]]})

    def test_partial_names_and_visual_descriptions(self):
        for instruction, key in (
            ("抓取左边的红什么软膏", "erythromycin"),
            ("抓取左边的红色药盒", "erythromycin"),
            ("抓取右边的蓝色药盒", "med_003"),
            ("抓取阿西什么维乳膏", "med_003"),
            ("抓取那个丁酸开头的乳膏", "hydrocortisone_butyrate"),
        ):
            with self.subTest(instruction=instruction):
                self.assertEqual(resolve(instruction, self.image, self.lines, self.boxes, [])[2], key)

    def test_conflicting_or_unconfirmed_description(self):
        for instruction in ("抓右边的红色药盒", "不要抓右边的蓝色药盒",
                            "抓取红霉素软膏那个蓝色药盒", "抓取黄色药盒"):
            with self.subTest(instruction=instruction), self.assertRaises(ValueError):
                resolve(instruction, self.image, self.lines, self.boxes, [])
