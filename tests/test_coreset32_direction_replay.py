from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import coreset32_branch_4090 as fast
from tools import coreset32_direction_replay as replay
from tools.coreset32_residual import bank_name, residual_views
from tools.residual_text import image_geometry
from tools.residual_text_runtime import normalized_boxes


class DirectionReplayTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51)
        torch.set_num_threads(1)
        self.cfg = dict(layers=[5, 11, 17, 23], hidden=7, feature_dim=4, input_dim=8,
                        image_size=16, patch_size=4, query_chunk=8, bank_chunk=17)
        self.decision = dict(rms=[[1., .65], [.7, .8], [.5, .6], [.9, .45]],
                             text_calibration=dict(center=[[.1, .2]], scale=[[.3, .4]]))
        self.model = fast.frozen.new_head(self.cfg, torch.randn(24, 2, 3, 8), "cpu").eval()
        self.features = torch.randn(3, 5, 4, 16, 8)
        self.proj = torch.randn(8, 4)
        self.pools = {
            bank_name(arm, layer, scale): torch.nn.functional.normalize(torch.randn(19, 8), dim=1)
            for arm in ("core", "four") for layer in range(4) for scale in ("global", "local")}
        self.boxes = normalized_boxes(image_geometry(27, 43), (27, 43))

    def source(self, features):
        res, d, four = residual_views(features, self.pools, self.proj, self.cfg)
        return dict(distance=d.numpy(), residual=res.numpy(), four_distance=four.numpy(), boxes=self.boxes)

    def batched(self):
        return fast.batches.readout(self.features, self.pools, self.proj, self.cfg, self.model,
                                    torch.tensor(self.decision["rms"]), self.decision["text_calibration"], 64)

    def test_source_and_batched_scores_match_frozen_static_average(self):
        baseline = self.batched()
        with replay.direction_mode():
            scores = self.batched()
        self.assertEqual(tuple(scores.shape), (3, 5, 25, 4, 4))
        self.assertEqual(scores.dtype, torch.float32)
        torch.testing.assert_close(scores[:, :, :1], baseline[:, :, :1])
        calibrated = fast.frozen.scores.apply_calibration(
            scores[:, :, 1:].mean(2, keepdim=True), self.decision["text_calibration"])
        torch.testing.assert_close(calibrated, baseline[:, :, 1:], atol=2e-6, rtol=1e-5)
        for item, expected in zip(self.features, scores):
            data = self.source(item)
            result = replay.patch_scores(data, self.model, self.decision, "cpu")
            self.assertEqual(result["scores"].dtype, np.float32)
            np.testing.assert_array_equal(result["boxes"], self.boxes)
            np.testing.assert_allclose(result["scores"], expected.numpy(), atol=2e-6)
            with torch.inference_mode():
                scaled = fast.frozen.scores.scaled_residual(
                    {"residual": torch.from_numpy(data["residual"])[None].float()},
                    torch.tensor(self.decision["rms"]), "HR")
                # Independent channel check also catches prompt permutations.
                vectors = [proj(scaled[0, :, k].permute(0, 2, 3, 1))
                           for k, proj in enumerate(self.model.projectors)]
                individual = torch.einsum("vhwd,pd->vphw", torch.stack(vectors).mean(0), self.model.directions)
                torch.testing.assert_close(expected[:, 1:], individual, atol=2e-6, rtol=1e-5)
                torch.testing.assert_close(expected[:, 1:].mean(1), self.model(scaled)[0][0, :, 0],
                                           atol=2e-6, rtol=1e-5)

    def test_mismatch_raises_and_restores_original_scorers(self):
        old_map, old_patch = fast.frozen.scores.calibrated_map, fast.original.patch_scores
        with patch.object(self.model, "readout", side_effect=lambda z: z[..., :1] + 10), \
                self.assertRaisesRegex(ValueError, "frozen T3"), replay.direction_mode():
            self.batched()
        self.assertIs(fast.frozen.scores.calibrated_map, old_map)
        self.assertIs(fast.original.patch_scores, old_patch)

    def test_lock_missing_source_replay_and_report_without_gpu(self):
        with TemporaryDirectory() as tmp:
            root, work = Path(tmp) / "sealed", Path(tmp) / "work"
            args = SimpleNamespace(final_dir=root, work_dir=work, mode="run", query_chunk=64,
                                   cap=16, target_gib=12, max_batch=4, dino_repo_dir=root / "dino",
                                   dino_weights=root / "weights")
            self.cfg["backbone_code"] = fast.frozen.backbone_hash(args.dino_repo_dir)
            rows = [dict(dataset="visa", category="part", partition="val", id=rid)
                    for rid in ("cached", "missing")]
            rows.append(dict(dataset="ld", category="part", partition="eval", id="target"))
            refs = {"visa__part": [], "ld__part": []}
            for name in refs:
                folder = root / "banks" / name
                folder.mkdir(parents=True)
                (folder / "index.json").touch()
                (folder / "coreset.npz").touch()
            path = fast.frozen.artifact_path(root, rows[0], "source")
            fast.frozen.atomic_npz(path, **self.source(self.features[0]))
            source = dict(identity=dict(config=fast.heat.fingerprint(self.cfg), decision=None),
                          files=dict(cached=fast.heat.sha256(path), missing="missing"))
            fast.heat.write_json(root / "source_lock.json", source)
            identity = {"code": "toy"}
            replayed = []

            def predict(group, *args):
                for row in group:
                    replayed.append(row["id"])
                    yield row, dict(scores=self.batched()[0].numpy(), boxes=self.boxes), 1

            with patch.object(fast, "torch", SimpleNamespace(device=lambda _: torch.device("cpu"))), \
                    patch.object(fast.frozen, "load_selected", return_value=(self.model, self.decision)), \
                    patch.object(fast.frozen, "FrozenDinoExtractor"), patch.object(fast.core, "bank_for"), \
                    patch.object(fast, "predict_group", side_effect=predict):
                lock = replay.cache(args, self.cfg, self.decision, rows, refs, identity)
            self.assertCountEqual(replayed, ["missing", "target"])
            args.mode = "report"
            with patch.object(fast.frozen, "load_selected", side_effect=AssertionError("Unexpected inference")):
                self.assertEqual(replay.cache(args, self.cfg, self.decision, rows, refs, identity), lock)
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    fast.cache(args, self.cfg, self.decision, rows, refs, identity)
                for row in rows:
                    path = fast.frozen.artifact_path(work, row, "patches")
                    data = fast.frozen.artifact_read(path, lock["files"][row["id"]])
                    self.assertEqual(data["scores"].shape, (5, 25, 4, 4))
                    np.testing.assert_array_equal(data["boxes"], self.boxes)
                args.work_dir = work / "empty"
                with self.assertRaises(FileNotFoundError):
                    replay.cache(args, self.cfg, self.decision, rows, refs, identity)


if __name__ == "__main__":
    unittest.main()
