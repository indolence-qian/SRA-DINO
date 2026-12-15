from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import coreset32_branch_4090 as fast
from tools.coreset32_residual import bank_name, residual_views
from tools.residual_text_runtime import make_record


class BatchedReplayTests(unittest.TestCase):
    def test_planner_prefers_fastest_batch_over_ten_gib(self):
        plan = fast.Planner(15, 48)
        plan.observe(4, 1., 1.3, 2.5, 3.3, 20.)
        self.assertEqual(plan.sizes, [31, 46])
        plan.observe(1, 1., 1.3, 1.7, 2., 20.)
        self.assertFalse(plan.trials)
        for n, elapsed, peak in [(31, 1., 10.6), (46, 2., 15.)]:
            for _ in range(2):
                plan.observe(n, elapsed, 1.3, peak, peak+1, 20.)
        self.assertEqual(plan.batch, 31)
        plan.reduce(46)
        self.assertEqual(plan.batch, 31)
        plan.reduce(31)
        self.assertEqual(plan.batch, 23)
        with self.assertRaises(RuntimeError):
            plan.reduce(1)

    def test_oom_retries_same_images_in_order(self):
        rows = [dict(id=i, dataset="toy", category="x") for i in range(8)]
        ext = SimpleNamespace(cfg={}, device=torch.device("cpu"),
                              model=SimpleNamespace(patch_embed=torch.nn.Identity(), blocks=[]))
        args = SimpleNamespace(workers=1, max_batch=4, query_chunk=64)
        def infer(items, *rest):
            if len(items) > 2:
                raise torch.cuda.OutOfMemoryError("simulated")
            return [i for i, _ in items]
        with patch.object(fast.batches, "decode", side_effect=lambda row, cfg: (row["id"], row["id"])), \
             patch.object(fast.batches, "infer", side_effect=infer), patch.object(fast, "clean"), \
             patch.object(torch.cuda, "reset_peak_memory_stats"), patch.object(torch.cuda, "memory_allocated", return_value=0), \
             patch.object(torch.cuda, "max_memory_allocated", return_value=0), \
             patch.object(torch.cuda, "max_memory_reserved", return_value=0):
            results = list(fast.predict_group(rows, args, ext, None, {}, {"rms": [1]}, fast.Planner(15, 4), 20))
        self.assertEqual([(r["id"], v["scores"], v["boxes"]) for r, v, _ in results],
                         [(i, i, i) for i in range(8)])
        self.assertNotIn("forward", ext.model.patch_embed.__dict__)

    def test_decode_and_hash(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.png"
            Image.new("RGB", (31, 27)).save(path)
            row = make_record("ld", "part", path, None, "eval")
            cfg = dict(tile_fraction=.6, image_size=16)
            views, boxes = fast.batches.decode(row, cfg)
            self.assertEqual(views.shape, (5, 16, 16, 3))
            np.testing.assert_array_equal(boxes[0], [0., 0., 1., 1.])
            path.write_bytes(b"replaced")
            with self.assertRaises(ValueError):
                fast.batches.decode(row, cfg)

    def test_batched_query_matches_serial(self):
        torch.set_num_threads(1)
        torch.manual_seed(85)
        cfg = dict(layers=[1, 2], hidden=8, feature_dim=4, input_dim=8, image_size=16, patch_size=4,
                   query_chunk=8, bank_chunk=17)
        q = torch.randn(3, 5, 2, 16, 8)
        proj = torch.randn(8, 4)
        banks = {bank_name(arm, layer, scale): torch.nn.functional.normalize(torch.randn(19, 8), dim=1)
                 for arm in ("core", "four") for layer in range(2) for scale in ("global", "local")}
        model = fast.frozen.new_head(cfg, torch.randn(24, 2, 3, 8), torch.device("cpu")).eval()
        decision = dict(rms=[[1., .8], [.7, .6]], text_calibration=dict(center=[[.1, .2]], scale=[[.3, .4]]))
        result = fast.batches.readout(q, banks, proj, cfg, model, torch.tensor(decision["rms"]),
                                      decision["text_calibration"], 64)
        for item, actual in zip(q, result):
            res, d, four = residual_views(item, banks, proj, cfg)
            data = dict(residual=res, distance=d, four_distance=four, boxes=torch.zeros(5, 4))
            expected = fast.original.patch_scores(data, model, decision, "cpu")["scores"]
            np.testing.assert_allclose(actual.numpy(), expected, atol=2e-6)

    def test_ranking_fallback_restores_original(self):
        old = fast.frozen.corrected_metrics
        with patch.object(fast.frozen, "corrected_metrics", return_value={"ok": True}) as cpu, \
             patch.object(fast.metrics, "corrected_metrics", side_effect=torch.cuda.OutOfMemoryError("mock")), \
             patch.object(fast, "clean"), patch.object(torch.cuda, "reset_peak_memory_stats"), fast.accelerated():
            self.assertTrue(fast.frozen.corrected_metrics(1, 2, 3, 4)["ok"])
            cpu.assert_called_once_with(1, 2, 3, 4)
        self.assertIs(fast.frozen.corrected_metrics, old)


if __name__ == "__main__":
    unittest.main()
