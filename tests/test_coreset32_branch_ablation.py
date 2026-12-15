import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

import coreset32_branch_ablation as experiment
import build_coreset32_branch_report as report
from tools.residual_text import image_geometry
from tools.residual_text_runtime import make_record, normalized_boxes


class BranchAblationTests(unittest.TestCase):
    def test_positive_is_applied_before_view_blending(self):
        values = np.full((5, 2, 3, 3), 2., np.float32)
        values[0, 1] = -1.
        data = dict(boxes=normalized_boxes(image_geometry(32, 32), (32, 32)), scores=values)
        maps = experiment.stitch(data, 16, .25)
        np.testing.assert_allclose(maps["distance"], 2.)
        np.testing.assert_allclose(maps["signed"], -.25)
        np.testing.assert_allclose(maps["positive"], .5)
        np.testing.assert_allclose(maps["distance"]+.1*maps["positive"], 2.05)

    def test_fused_peak_and_region_mass(self):
        d = np.array([[6, 2], [0, 4]], np.float32)
        f = np.array([[6, 8], [0, 4]], np.float32)
        mask = np.array([[True, True], [False, False]])
        case = dict(share=report.contribution(dict(distance=d, fusion=f), mask, 5))
        ratios = report.shares([case])
        self.assertAlmostEqual(ratios["peak"]["text_share"], 6/8)
        self.assertAlmostEqual(ratios["gt"]["text_share"], 6/14)
        self.assertAlmostEqual(ratios["all"]["distance_share"], 12/18)
        self.assertEqual(ratios["background"]["text_share"], 0)
        self.assertIsNone(ratios["false_region"]["text_share"])

    def test_sweep_and_portable_ratio_values(self):
        d = np.array([[0, 2], [1, 4]], np.float32)
        t = np.array([[-1, 1], [0, 5]], np.float32)
        maps = dict(distance=d, signed=t, positive=t.clip(min=0), fusion=d+.1*t.clip(min=0))
        scales = dict(distance=dict(center=2, scale=2), signed=dict(center=-1, scale=1))
        np.testing.assert_allclose(experiment.combine("mix50", maps, scales), .25*(d-2)+.5*(t+1))
        source = dict(scales=scales, thresholds={m: dict(pixel=1.) for m in maps})
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            Image.new("RGB", (32, 16)).save(folder/"test.png")
            row = make_record("ld", "part", folder/"test.png", None, "eval")
            report.render(folder, row, np.zeros_like(d, bool), maps, source, 32)
            payload = (folder/"share.js").read_text(encoding="ascii").split('"')[3]
            values = np.frombuffer(base64.b64decode(payload), dtype="<u2")
            np.testing.assert_array_equal(values, [65535, 476, 0, 1111])
            self.assertTrue((folder/"fusion_error.jpg").is_file())


if __name__ == "__main__":
    unittest.main()
