import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

import build_coreset32_ld_report as ld_report
import coreset32_residual_experiment as experiment
import full_memory_residual_experiment as base
import render_four_dataset_heatmaps as heat
from test_residual_text import FakeExtractor
from tools.coreset32_residual import add_candidates, candidate_plan, finish_bank, nearest_delta
from tools.residual_text_runtime import make_record


class Coreset32Tests(unittest.TestCase):
    def check_nearest(self, device):
        rng = np.random.default_rng(56)
        values = torch.from_numpy(rng.normal(size=(32, 13)).astype(np.float16)).to(device).float()
        values[21] = values[1]
        q, b = normalize(values[[21, 31, 17]], dim=-1), normalize(values, dim=-1)
        expected = q - b[(q @ b.T).argmax(1)]
        actual = nearest_delta(q, b, 2, 7)
        torch.testing.assert_close(actual, expected)

    def test_exact_search_cpu(self):
        torch.set_num_threads(1)
        self.check_nearest(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_exact_search_cuda(self):
        self.check_nearest(torch.device("cuda:0"))

    def test_four_references_are_identical_when_no_extra_normal_images_exist(self):
        cfg = dict(image_size=32, patch_size=8, layers=[0], bank_budget=20,
                   candidate_limit=28, input_dim=8, projection_dim=4, seed=42)
        plans = candidate_plan(cfg, 4, ("toy", "part"))
        rng = np.random.default_rng(23)
        for i in range(4):
            add_candidates(plans, i, rng.normal(size=(5, 1, 16, 8)).astype(np.float16))
        arrays, _ = finish_bank(plans, cfg, ("toy", "part"), "cpu")
        for name in ("global_0", "local_0", "global_0_indices", "local_0_indices"):
            np.testing.assert_array_equal(arrays["four_" + name], arrays["core_" + name])

    def test_fresh_t3_bounded_banks_no_previous_weights_and_portable_report(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            work, old, dino = (root / n for n in ("new", "old", "dino"))
            old.mkdir()
            dino.mkdir()
            (dino / "hubconf.py").write_text("# test fixture\n")
            dino_weight, clip_weight = root / "dino.pth", root / "clip.pt"
            dino_weight.write_bytes(b"toy dino")
            clip_weight.write_bytes(b"toy clip")
            rng = np.random.default_rng(47)

            def image(dataset, category, name, part, defect=False, empty=False):
                path = root / f"{dataset}_{category}_{name}.png"
                pixels = rng.integers(10, 180, size=(40, 49, 3), dtype=np.uint8)
                mask = None
                if defect:
                    truth = np.zeros((40, 49), np.uint8)
                    if not empty:
                        truth[7:17, 5:16] = 255
                        pixels[truth > 0] = [240, 20, 10]
                    mask = path.with_suffix(".mask.png")
                    Image.fromarray(truth).save(mask)
                Image.fromarray(pixels).save(path)
                return make_record(dataset, category, path, mask, part)

            cal = image("visa", "a", "cal", "train")
            rows = [cal, image("visa", "a", "normal", "train"), image("visa", "a", "bad", "train", True),
                    image("visa", "b", "normal", "val"), image("visa", "b", "bad", "val", True)]
            for dataset in heat.TARGETS:
                rows.append(image(dataset, "x", "bad", "eval", True, dataset == "btad"))
                if dataset != "ld":
                    rows.append(image(dataset, "x", "normal", "eval"))
            original, train_catalog = [], {}
            for key in base.grouped(rows):
                refs = [image(*key, f"reference{j}", "reference") for j in range(34 if key[0] == "mvtec" else 5)]
                original.extend(reversed(refs[:4]))
                train_catalog[key] = [(key[1], "good", r["image_path"], None) for r in refs]
            train_catalog["visa", "a"].append(("a", "good", cal["image_path"], None))
            heat.write_json(old / "manifest.json", rows)
            heat.write_json(old / "references.json", original)
            geometry = dict(layers=[0], dino_sha=heat.sha256(dino_weight), image_size=32, patch_size=8,
                 dino_model_name="test", input_dim=8, eval_size=32, high_weight=.25, tile_fraction=.6, precision="fp32")
            heat.write_json(old / "config.json", dict(protocol=heat.PROTOCOL, calibration_ids=[cal["id"]],
                manifest_sha=heat.sha256(old / "manifest.json"), references_sha=heat.sha256(old / "references.json"), **geometry))
            original_files = {p.name: heat.sha256(p) for p in old.iterdir()}
            args = SimpleNamespace(work_dir=work, cohort_dir=old, data_roots="{}", dino_repo_dir=dino,
                dino_weights=dino_weight, clip_weights=clip_weight, layers="0", precision="fp32", dino_model_name="test",
                shards=2, seed=42, epochs=2, batch_size=2, image_size=32, patch_size=8, input_dim=8, feature_dim=4,
                hidden=8, eval_size=32, selection_size=16, query_chunk=8, bank_chunk=16, image_fpr=.05, pixel_fpr=.01,
                high_weight=.25, tile_fraction=.6, lr=.001, normal_count=32, bank_budget=20, candidate_limit=28, projection_dim=4)
            device = torch.device("cpu")
            old_protocol = base.PROTOCOL
            with experiment.runtime():
                with patch.object(experiment, "entries", side_effect=lambda ds, c, kind, *_: train_catalog[ds, c] if kind == "TRAIN" else []):
                    experiment.prepare(args)
                with patch.object(experiment, "entries", side_effect=AssertionError("Resume opened TRAIN data")):
                    experiment.prepare(args)
                refs = heat.read_json(work / "references.json")
                self.assertEqual(len(refs["mvtec__x"]), 32)
                self.assertEqual([r["id"] for r in refs["mvtec__x"][:4]], [r["id"] for r in original if r["dataset"] == "mvtec"])
                self.assertNotIn(cal["id"], [r["id"] for r in refs["visa__a"]])
                self.assertFalse((work / "t3_selected.pt").exists())
                states = rng.normal(size=(24, 2, 3, 6)).astype(np.float32)
                with patch.object(base, "FrozenDinoExtractor", FakeExtractor), patch.object(base, "encode_text_bank", return_value=(None, states)):
                    for shard in range(2):
                        base.run_features(work, shard, device, "source")
                    base.train(work, device)
                    for shard in range(2):
                        base.run_features(work, shard, device, "predictions")
                cfg, manifest = base.cfg_and_rows(work)
                sealed = base.selection(work, cfg)
                self.assertGreaterEqual(sealed["epoch"], 1)
                self.assertEqual(len(heat.read_json(work / "training_history.json")), 2)
                self.assertEqual(len(base.lock_artifacts(work, cfg, manifest, "predictions")["files"]), 7)
                index = heat.read_json(work / "banks/mvtec__x/index.json")
                for arm in ("core", "four"):
                    stats = [v for v in index["selection"] if v["arm"] == arm]
                    self.assertEqual(sum(v["kept"] for v in stats), 20)
                    self.assertTrue(all(v["candidates"] <= 28 for v in stats))
                with patch.object(base, "FrozenDinoExtractor", side_effect=AssertionError("Resuming recomputed a bank")):
                    for shard in range(2):
                        base.run_features(work, shard, device, "predictions")
                        base.evaluate(work, shard)
                report = experiment.build_report(work, .1)
                data = json.loads((report / "analysis.json").read_text(encoding="utf-8"))
                self.assertEqual(data["experiment"]["protocol"], experiment.PROTOCOL)
                self.assertEqual(data["images"], 7)
                self.assertEqual(len(data["summary"]), 16)
                self.assertTrue(all(p["I_AUROC"] is None for p in data["summary"] if p["dataset"] == "ld"))
                with ZipFile(report / "coreset32_residual_report.zip") as bundle:
                    self.assertIsNone(bundle.testzip())
                    assets = json.loads(bundle.read("asset_manifest.json"))["files"]
                    self.assertEqual(set(bundle.namelist()), {*assets, "asset_manifest.json"})
                    self.assertIn("32 张正常图 Coreset 双残差基线", bundle.read("index.html").decode())
            self.assertEqual(base.PROTOCOL, old_protocol)
            self.assertEqual(original_files, {p.name: heat.sha256(p) for p in old.iterdir()})
            before = {p.relative_to(work): heat.sha256(p) for p in work.rglob("*") if p.is_file()}
            lock_sha = before[Path("predictions_lock.json")]
            with self.assertRaisesRegex(ValueError, "Prediction lock differs"):
                ld_report.build(work, root / "wrong_run", expected_images=1)
            with self.assertRaisesRegex(ValueError, "must be separate"):
                ld_report.build(work, work / "overlap", expected_sha=lock_sha, expected_images=1)
            with patch.object(base, "FrozenDinoExtractor", side_effect=AssertionError("Report attempted inference")):
                output = ld_report.build(work, root / "ld_report", expected_sha=lock_sha, expected_images=1)
            ld = heat.read_json(output / "analysis.json")
            self.assertEqual(ld["images"], 1)
            self.assertEqual(ld["sampling"]["fraction"], 1.)
            self.assertEqual({p["dataset"] for p in ld["summary"]}, {"ld"})
            self.assertEqual(len(ld["paired"]), 6)
            self.assertTrue(all(p["I_AUROC"] is None for p in ld["summary"]))
            self.assertEqual(len(ld["cases"][0]["files"]), 4)
            with ZipFile(output / ld_report.ARCHIVE) as bundle:
                self.assertIsNone(bundle.testzip())
                assets = json.loads(bundle.read("asset_manifest.json"))["files"]
                self.assertEqual(set(bundle.namelist()), {*assets, "asset_manifest.json"})
                self.assertTrue(all(v in assets for files in ld["cases"][0]["files"].values() for v in files.values()))
                self.assertIn("不抽样", bundle.read("gallery.html").decode())
            with self.assertRaises(FileExistsError):
                ld_report.build(work, output, expected_sha=lock_sha, expected_images=1)
            self.assertEqual(before, {p.relative_to(work): heat.sha256(p) for p in work.rglob("*") if p.is_file()})
            ld_path = work / "predictions" / (ld["cases"][0]["id"] + ".npz")
            ld_path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Locked prediction has changed"):
                ld_report.build(work, root / "changed_source", expected_sha=lock_sha, expected_images=1)
            self.assertFalse((root / "changed_source").exists())


if __name__ == "__main__":
    unittest.main()
