import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch

from tools.coreset32_cuda_metrics import corrected_metrics
from tools.text_ablation import corrected_metrics as reference


class Coreset32MetricTests(unittest.TestCase):
    device = torch.device("cpu")

    def check(self, masks, maps, labels, threshold=.25):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No positive class found.*")
            expected = reference(masks, maps, labels, threshold)
        if not masks.any():
            expected["F1_best"] = None
        actual = corrected_metrics(masks, maps, labels, threshold, self.device)
        self.assertEqual(set(actual), set(expected))
        for key, value in expected.items():
            if isinstance(value, float):
                self.assertAlmostEqual(actual[key], value, places=10, msg=key)
            else:
                self.assertEqual(actual[key], value, key)
        return actual

    def test_one_sort_ties_signed_positive_and_empty_anomaly(self):
        rng = np.random.default_rng(909)
        masks = rng.random((5, 64, 48)) > .79
        masks[:2] = False
        scores = rng.standard_normal(masks.shape).astype(np.float32)
        for maps in (scores, scores.clip(min=0), np.round(scores * 4) / 4,
                     np.full_like(scores, .25), scores[:, :, ::-1]):
            with patch("torch.sort", wraps=torch.sort) as sort:
                point = self.check(masks, maps, [False, True, True, True, True])
                self.assertEqual(sort.call_count, 1)
            self.assertEqual(point["abnormal_images"], 4)

    def test_partial_pro_with_repeated_fpr_and_cut_inside_tie(self):
        # Ten negatives, three positives. FPR .30 exactly at a vertical segment,
        # or strictly inside a group of equal scores containing both classes.
        masks = np.array([[[0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0]]], bool)
        maps = np.arange(13, 0, -1, dtype=np.float32).reshape(masks.shape)
        self.check(masks, maps, [True])
        maps[..., 2:7] = 10
        self.check(masks, maps, [True])
        self.check(masks, np.zeros_like(maps), [True])

    def test_image_label_independence_and_single_class(self):
        for mask in (False, True):
            masks = np.full((3, 5, 9), mask, bool)
            scores = np.linspace(0., 1., masks.size).reshape(masks.shape)
            for labels in ([False]*3, [True]*3, [True, False, True]):
                self.check(masks, scores, labels)

    def test_eight_connectivity_strict_threshold_and_small_recall(self):
        masks = np.zeros((2, 100, 100), bool)
        masks[0, 2:12, 2:12] = np.eye(10, dtype=bool)
        masks[0, 20, :11] = True
        masks[0, 25, :10] = True
        scores = np.full(masks.shape, .25, np.float32)
        scores[0, 2, 2] = .26
        point = self.check(masks, scores, [True, False])
        self.assertEqual(point["small_components"], 2)
        self.assertEqual(point["small_hits_source_threshold"], 1)

    def test_invalid_shapes_nonfinite_and_oom_propagation(self):
        maps = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
        masks = maps > 6
        for bad, labels in ((maps[0], [True]), (maps, []), (maps * np.nan, [True])):
            with self.assertRaises(ValueError):
                corrected_metrics(masks, bad, labels, .3, self.device)
        with patch("torch.sort", side_effect=torch.cuda.OutOfMemoryError("mock")):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                corrected_metrics(masks, maps, [True], .3, self.device)


if __name__ == "__main__":
    unittest.main()
