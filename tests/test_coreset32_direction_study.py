import base64
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import coreset32_direction_study as study
from tools.residual_text import image_geometry
from tools.residual_text_runtime import normalized_boxes


class DirectionStudyTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.data = dict(scores=self.rng.standard_normal((5, 25, 4, 4)).astype("f"),
                         boxes=normalized_boxes(image_geometry(51, 37), (51, 37)))
        self.data["scores"][:, :1] = .6
        self.params = dict(center=[[.1, .3]], scale=[[.3, .8]])
        self.state = dict(strength=.1, beta=.25, temperature=.2,
                          calibration={a: self.params for a in study.ARMS})

    def test_patchwise_signed_top_k_and_softmax(self):
        raw = self.data["scores"][:, 1:]
        raw[0, :, 0, 0] = -np.arange(1, 25)
        raw[1, :, 0, 0] = np.arange(1, 25)
        actual = study.aggregate(raw, .2)
        tensor = torch.as_tensor(raw).double()
        np.testing.assert_allclose(actual["mean"], tensor.mean(1), atol=1e-6)
        for k in (1, 3, 5):
            np.testing.assert_allclose(actual[f"top{k}"], tensor.topk(k, 1).values.mean(1), atol=1e-6)
        self.assertEqual(actual["top3"][0, 0, 0], -2)
        self.assertEqual(actual["top3"][1, 0, 0], 23)
        expected = (tensor * torch.softmax(tensor/.2, dim=1)).sum(1)
        np.testing.assert_allclose(actual["softmax"], expected, atol=2e-6)
        with self.assertRaises(ValueError):
            study.aggregate(raw, 0)
        with self.assertRaises(ValueError):
            study.aggregate(raw[:, :23], 1)

    def test_calibration_regions_and_zero_residual(self):
        raw = self.data["scores"][:, 1:]
        raw[0] = -1
        raw[1:] = 2
        temperature, params = study.fit([self.data], dict(text_calibration=self.params))
        self.assertGreater(temperature, 0)
        self.assertEqual(params["mean"], self.params)
        for arm in ("top1", "top3", "top5", "softmax"):
            np.testing.assert_allclose(params[arm]["center"][0], [0, 2], atol=1e-6)
            self.assertEqual(params[arm]["scale"][0], [1e-4, 1e-4])
        raw.fill(0)
        maps, _ = study.stitch(self.data, dict(self.state, calibration=params), 24)
        for arm in study.ARMS:
            np.testing.assert_array_equal(maps[arm+"_text"], 0)
            np.testing.assert_array_equal(maps[arm], maps["replay_d"])

    def test_mean_reproduces_view_clipping_and_hann_blend(self):
        maps, winner = study.stitch(self.data, self.state, 24)
        s = torch.from_numpy(self.data["scores"])[None]
        boxes = torch.from_numpy(self.data["boxes"])[None]
        text = study.frozen.scores.apply_calibration(s[:, :, 1:].mean(2, keepdim=True), self.params)
        expected = study.frozen.fuse_views(s[:, :, :1]+.1*text.clamp_min(0), boxes, 24, True, .25)
        np.testing.assert_allclose(maps["mean"], expected[0, 0], atol=2e-6)
        np.testing.assert_array_equal(winner, s[0, 0, 1:].argmax(0))
        self.assertEqual(set(maps), set(study.NAMES)-set(study.base.OFFICIAL))
        for arm in study.ARMS:
            np.testing.assert_array_equal(maps[arm], maps["replay_d"]+.1*maps[arm+"_text"])

    def test_offline_ranks_match_actual_attention_and_ties(self):
        raw = self.data["scores"][0, 1:]
        raw[:, 0, 0] = 0
        packed = base64.b64decode(study.report.encoded_ranks(raw, .2))
        records = np.frombuffer(packed, dtype=[("ids", "u1", (5,)), ("weights", "<u2", (5,))])
        self.assertEqual(len(records), 16)
        np.testing.assert_array_equal(records[0]["ids"], np.arange(5))
        expected = torch.softmax(torch.as_tensor(raw).reshape(24, -1).T/.2, dim=-1).topk(5).values
        np.testing.assert_allclose(records["weights"]/65535., expected, atol=1e-5)

    def test_source_decision_cannot_use_target_or_be_rewritten(self):
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(work_dir=Path(tmp), mode="run", version="20261222_v01")
            cal = [dict(dataset="visa", partition="train", mask_path=None, category="x")]
            val = [dict(dataset="visa", partition="val", category="y")]
            lock = dict(files={"source": "test"})
            cfg = dict(selection_size=12, eval_size=24, high_weight=.25, pixel_fpr=.01, image_fpr=.05)
            decision = dict(text_calibration=self.params, snapshot_sha="test", epoch=2, text_strength=.1,
                            thresholds={k: dict(image=1., pixel=.5) for k in study.base.OFFICIAL.values()})
            with self.assertRaisesRegex(ValueError, "only normal VisA"):
                study.calibrate(args, cfg, decision, [dict(dataset="ld", partition="eval")], [], lock)
            with patch.object(study.frozen, "unchanged"), patch.object(study, "read", return_value=self.data), \
                    patch.object(study, "evaluation_truth", return_value=(np.ones((12, 12)), {})), \
                    patch.object(study.frozen.scores, "metric_point", return_value=dict(P_AP=.7, PRO_exact=.6)):
                result = study.calibrate(args, cfg, decision, val, cal, lock)
            self.assertEqual(result["selected"], "mean")
            self.assertEqual(set(result["thresholds"]), set(study.NAMES))
            args.mode = "report"
            self.assertEqual(result, study.calibrate(args, cfg, decision, val, cal, lock))
            study.heat.write_json(args.work_dir / "source_decision.json", dict(result, selected="top5"))
            with self.assertRaises(ValueError):
                study.calibrate(args, cfg, decision, val, cal, lock)

    def test_share_uses_matching_distance_and_preserves_empty_mask_label(self):
        maps, winner = study.stitch(self.data, self.state, 24)
        maps.update(distance=np.ones((24, 24)), fusion=np.full((24, 24), 1.5))
        source = dict(self.state, thresholds={m: dict(pixel=.5) for m in study.NAMES})
        row = dict(id="image1", category="shaft", dataset="ld", image_path="a.jpg", mask_path="a.png")
        case = study.report.case_info(row, maps, winner, np.zeros((24, 24), bool), source, study.ARMS)
        self.assertTrue(case["label"])
        self.assertEqual(case["share"]["fusion"]["all"]["text"], .5*24**2)
        for arm in study.ARMS:
            score = case["share"][arm]["all"]["text"]
            # Contribution is the actual addition after rounding to FP32.
            added = maps[arm] - maps["replay_d"]
            self.assertEqual(score, added.sum(dtype=np.float64))
            np.testing.assert_allclose(added, .1*maps[arm+"_text"], atol=1e-7)
            self.assertEqual(case["share"][arm]["gt"]["pixels"], 0)


if __name__ == "__main__":
    unittest.main()
