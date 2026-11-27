import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

from build_coreset_t3_hr_report import build_report
from build_coreset_t3_matching_report import at_fpr, build_report as build_matching_report
import coreset_t3_hr_experiment as experiment
import coreset_t3_matching_ablation as matching
import render_four_dataset_heatmaps as heat
from test_residual_text import FakeExtractor
from tools.coreset_t3_hr import normal_residual
from tools.residual_text_runtime import atomic_npz, make_record, save_torch
from tools.text_ablation import MODES, TextMatcher


class CoresetT3Tests(unittest.TestCase):
    def test_nearest_residual_uses_signed_vector_of_highest_cosine_patch(self):
        query = torch.tensor([[4., 3.], [-1., 0.], [0., 0.]])
        bank = torch.tensor([[4., 0.], [0., 7.], [-3., 0.]])
        expected = normalize(query) - normalize(bank)[[0, 2, 0]]
        for chunk in (1, 2, 8):
            torch.testing.assert_close(matching.nearest_residual(query, bank, chunk), expected)

    def test_matched_fpr_uses_strict_comparison_and_preserves_ties(self):
        rows = [dict(label=label, soft=dict(score=score)) for label, score in
                [(False, .8), (False, .8), (False, .3), (False, .1), (True, .9), (True, .8)]]
        point = at_fpr(rows, "soft", .25)
        self.assertEqual((point["matched_fp_budget"], point["matched_fp"], point["matched_recall"]), (1, 0, .5))
        self.assertIsNone(at_fpr(rows[4:], "soft", .05)["matched_recall"])

    def test_cosine_softmax_retains_signed_vector_and_uses_whole_bank(self):
        query = torch.tensor([[3., 1.], [0., -5.], [0., 0.]])
        bank = torch.tensor([[1., 0.], [0., 2.], [-3., 0.], [1., -1.]])
        q, b = normalize(query), normalize(bank)
        expected = q - torch.softmax((q @ b.T) / .43, -1) @ b
        for chunk in (1, 2, 8):
            torch.testing.assert_close(normal_residual(query, bank, .43, chunk), expected)
        self.assertLess(float(expected[1, 1]), 0)
        self.assertFalse(torch.allclose(expected, q - b[(q @ b.T).argmax(-1)]))

    def test_locked_four_dataset_workflow_and_relocatable_archive(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root, cohort, text_root, parent = (base / name for name in ("run", "v1", "t3", "parent"))
            rng = np.random.default_rng(42)

            def row(dataset, name, partition, anomaly=False, empty=False):
                image = base / f"{dataset}_{name}.png"
                rgb = rng.integers(0, 180, (40, 48, 3), dtype=np.uint8)
                mask_path = None
                if anomaly:
                    mask_path = image.with_suffix(".mask.png")
                    mask = np.zeros((40, 48), np.uint8)
                    if not empty:
                        rgb[5:18, 7:20, 0] = 255
                        mask[5:18, 7:20] = 255
                    Image.fromarray(mask).save(mask_path)
                Image.fromarray(rgb).save(image)
                return make_record(dataset, "object", image, mask_path, partition)

            cal = [row("visa", f"cal{i}", "train") for i in range(2)]
            targets = [row(ds, f"anomaly{i:02d}", "eval", True, ds == "btad")
                       for ds in heat.TARGETS for i in range(3)]
            targets += [row(ds, f"normal{i:02d}", "eval")
                        for ds in heat.TARGETS if ds != "ld" for i in range(3)]
            references = [row(ds, f"normal_train{i:02d}", "reference") for ds in ("visa", *heat.TARGETS)
                          for i in range(34 if ds == "mvtec" else 2)]
            references += [dict(r, partition="reference", mask_path=None) for r in targets]
            heat.write_json(cohort / "manifest.json", targets)
            heat.write_json(cohort / "config.json", dict(protocol=heat.PROTOCOL, manifest_sha=heat.sha256(cohort / "manifest.json")))
            parent_cfg = dict(calibration_ids=[r["id"] for r in cal])
            heat.write_json(parent / "config.json", parent_cfg)
            heat.write_json(parent / "manifest.json", cal)
            heat.write_json(parent / "normal_stats.json", dict(fingerprint=heat.fingerprint(parent_cfg), rms={"residual": [[1., 1.]]}))
            parent_hashes = {path.name: heat.sha256(path) for path in parent.glob("*.json")}
            settings = dict(dino_repo_dir=str(base / "dino"), dino_model_name="synthetic-only", dino_weights="unused",
                            dino_sha="unused", backbone_code=heat.fingerprint({}), layers=[0], input_dim=8,
                            feature_dim=4, data_seed=9, image_size=32, patch_size=8, eval_size=32,
                            tile_fraction=.6, high_weight=.25, precision="fp32", hidden=8)
            text_cfg = dict(protocol="frozen_visual_text_readouts_v1", base_work_dir=str(parent), settings=settings,
                            prompts=list(range(24)), templates=list(range(3)), parent_artifacts=parent_hashes,
                            base_fingerprint=heat.fingerprint(parent_cfg))
            heat.write_json(text_root / "config.json", text_cfg)
            states = rng.normal(size=(24, 2, 3, 6)).astype(np.float32)
            bank = text_root / "text_bank.npz"
            atomic_npz(bank, paired_states=states)
            fingerprint, bank_sha = heat.fingerprint(text_cfg), heat.sha256(bank)
            heat.write_json(bank.with_suffix(".json"), dict(sha=bank_sha, fingerprint=fingerprint))
            head = TextMatcher(1, 4, states, MODES["T3"], 8)
            snapshot = text_root / "heads/seed42/T3/through15.pt"
            save_torch(snapshot, dict(identity=dict(fingerprint=fingerprint, text_bank=bank_sha, seed=42, arm="T3"),
                                      epoch=9, state_dict=head.state_dict(), calibration=dict(center=[[0., 0.]], scale=[[1., 1.]])))
            preset = dict(seed=42, horizon=15, text_epoch=9, text_sha=heat.sha256(snapshot), high_weight=.25)
            args = SimpleNamespace(work_dir=root, cohort_dir=cohort, text_work_dir=text_root, text_parent_dir=None,
                                   data_roots="{}", shards=2, bank_budget=8, candidate_limit=32, projection_dim=4,
                                   query_chunk=3, temperature=.07, image_fpr=.05, pixel_fpr=.01, memory_seed=42,
                                   device="cpu", shard=0)
            with patch.object(experiment, "load_preset", return_value=preset), patch.object(
                    experiment, "normal_catalog", return_value=references):
                experiment.prepare(args)
                experiment.prepare(args)
            chosen = heat.read_json(root / "references.json")
            self.assertEqual(len(chosen["mvtec__object"]), 32)
            self.assertEqual(len(chosen["ld__object"]), 2)
            self.assertFalse({r["id"] for r in targets} & {r["id"] for rows in chosen.values() for r in rows})
            mask = Path(targets[0]["mask_path"])
            hidden = mask.rename(mask.with_suffix(".hidden"))
            with patch.object(experiment, "FrozenDinoExtractor", FakeExtractor):
                experiment.calibrate(args)
                for args.shard in range(2):
                    experiment.run_predictions(args, "eval")
            with self.assertRaises(FileNotFoundError):
                experiment.evaluate(args)
            cfg = experiment.configuration(root)
            lock = experiment.seal(root, cfg, "eval")
            self.assertEqual(set(lock["scores"]), {r["id"] for r in targets})
            hidden.rename(mask)
            with patch.object(experiment, "FrozenDinoExtractor", side_effect=AssertionError("cache miss")):
                for args.shard in range(2):
                    experiment.run_predictions(args, "eval")
                    experiment.evaluate(args)
            self.assertEqual(heat.read_json(root / "metrics/btad__object.json")["point"]["empty_masks"], 3)
            self.assertIsNone(heat.read_json(root / "metrics/ld__object.json")["point"]["I_AUROC"])
            output = build_report(root, .1)
            report = heat.read_json(output / "analysis.json")
            self.assertEqual(report["total"], len(targets))
            self.assertEqual(len(report["cases"]), 7)
            self.assertEqual(report["thresholds"]["normal_images"], 2)
            self.assertEqual({r["dataset"] for r in report["cases"]}, set(heat.TARGETS))
            moved = base / "different directory"
            with ZipFile(root / "coreset_t3_hr_report.zip") as archive:
                archive.extractall(moved)
            files = json.loads((moved / "asset_manifest.json").read_text(encoding="utf-8"))["files"]
            self.assertTrue({"index.html", "gallery.html", "per_image.csv"} <= files.keys())
            for case in report["cases"]:
                self.assertEqual(set(case["files"]), {"original", "gt", "heatmap", "overlay", "errors"})
                for path in case["files"].values():
                    self.assertEqual(hashlib.sha256((moved / path).read_bytes()).hexdigest(), files[path])
            self.assertEqual({path.name: heat.sha256(path) for path in parent.glob("*.json")}, parent_hashes)
            self.check_nearest_comparison(base / "ablation", root, targets)
            damaged = experiment.score_path(root, "eval", targets[0])
            damaged.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Sealed array changed"):
                experiment.seal(root, cfg, "eval")

    def check_nearest_comparison(self, root, soft_root, targets):
        original_sha = {p: heat.sha256(p) for p in soft_root.rglob("*") if p.is_file()}
        with self.assertRaisesRegex(ValueError, "separate"):
            matching.prepare(soft_root, soft_root, 2)
        matching.prepare(root, soft_root, 2)
        gt = Path(targets[0]["mask_path"])
        hidden = gt.rename(gt.with_suffix(".hidden"))
        device = torch.device("cpu")
        with patch.object(experiment, "FrozenDinoExtractor", FakeExtractor):
            matching.calibrate(root, device)
            for shard in range(2):
                matching.predict(root, "eval", shard, device)
        with self.assertRaises(FileNotFoundError):
            matching.evaluate(root, 0)
        lock = matching.lock(root, "eval")
        soft_lock = heat.read_json(experiment.seal_path(soft_root, "eval"))
        self.assertEqual(lock["banks"], soft_lock["banks"])
        self.assertEqual(lock["scores"].keys(), soft_lock["scores"].keys())
        self.assertNotEqual(lock["scores"], soft_lock["scores"])
        hidden.rename(gt)
        with patch.object(experiment, "FrozenDinoExtractor", side_effect=AssertionError("cache miss")):
            matching.calibrate(root, device)
            for shard in range(2):
                matching.predict(root, "eval", shard, device)
                matching.evaluate(root, shard)
        page = build_matching_report(root, .1)
        payload = heat.read_json(page / "analysis.json")
        self.assertEqual(payload["total"], len(targets))
        self.assertEqual(len(payload["summary"]), 8)
        self.assertEqual(payload["soft_lock_sha256"], original_sha[experiment.seal_path(soft_root, "eval")])
        self.assertEqual(len(payload["cases"]), 7)
        soft = [r for r in payload["summary"] if r["method"] == "soft"]
        for row, old in zip(soft, heat.read_json(soft_root / "reports" / "summary.json")):
            self.assertEqual({k: row[k] for k in old}, old)
        with ZipFile(root / "coreset_t3_matching_report.zip") as zip_file:
            ends = ("index.html", "gallery.html", "summary.csv", "paired.csv", "per_image.csv")
            self.assertTrue(set(ends) <= set(zip_file.namelist()))
            manifest = json.loads(zip_file.read("asset_manifest.json"))["files"]
            for case in payload["cases"]:
                for files in case["files"].values():
                    for path in files.values():
                        self.assertEqual(hashlib.sha256(zip_file.read(path)).hexdigest(), manifest[path])
        self.assertEqual({p: heat.sha256(p) for p in soft_root.rglob("*") if p.is_file()}, original_sha)


if __name__ == "__main__":
    unittest.main()
