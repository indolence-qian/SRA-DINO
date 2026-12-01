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

from build_full_memory_residual_report import build_report
import full_memory_residual_experiment as experiment
import render_four_dataset_heatmaps as heat
from test_residual_text import FakeExtractor
from tools.full_memory_residual import match_pool
from tools.residual_text_runtime import make_record


class FullMemoryTests(unittest.TestCase):
    def test_nested_control_and_all_bank_chunks_match_brute_force(self):
        rng = np.random.default_rng(45)
        bank = rng.normal(size=(35, 8)).astype(np.float16)
        bank[32] = bank[0]
        query = torch.from_numpy(bank[[0, 34, 12]].astype(np.float32))
        q, b = normalize(query), normalize(torch.from_numpy(bank.astype(np.float32)))
        expected = q - b[(q @ b.T).argmax(-1)]
        four = (q - b[(q @ b[:4].T).argmax(-1)]).norm(dim=-1)
        self.assertGreater(float(four[1]), .1)
        for chunk in (1, 5, 64):
            r, d4 = match_pool(query, bank, 4, 2, chunk)
            torch.testing.assert_close(r, expected)
            torch.testing.assert_close(d4, four)

    def test_fresh_t3_with_old_cohort_and_relocatable_four_arm_report(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(43)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "new"
            work.mkdir()
            cohort = root / "old"
            cohort.mkdir()
            dino = root / "dino"
            dino.mkdir()
            (dino / "hubconf.py").write_text("# synthetic backbone\n")
            dino_weights, clip_weights = root / "dino.pth", root / "clip.pt"
            dino_weights.write_bytes(b"test-only DINO weights")
            clip_weights.write_bytes(b"test-only CLIP weights")

            def row(dataset, cat, name, split, anomalous=False, empty=False):
                path = root / f"{dataset}_{cat}_{name}.png"
                rgb = rng.integers(20, 175, (40, 48, 3), dtype=np.uint8)
                mask = None
                if anomalous:
                    gt = np.zeros((40, 48), np.uint8)
                    if not empty:
                        gt[5:14, 6:16] = 255
                        rgb[gt > 0] = [245, 8, 8]
                    mask = path.with_suffix(".mask.png")
                    Image.fromarray(gt).save(mask)
                Image.fromarray(rgb).save(path)
                return make_record(dataset, cat, path, mask, split)

            cal = row("visa", "a", "cal", "train")
            queries = [cal, row("visa", "a", "normal", "train"), row("visa", "a", "defect", "train", True),
                       row("visa", "b", "normal", "val"), row("visa", "b", "defect", "val", True)]
            for name in heat.TARGETS:
                queries.append(row(name, "x", "defect", "eval", True, name == "btad"))
                if name != "ld":
                    queries.append(row(name, "x", "normal", "eval"))
            refs = []
            old_refs = []
            for dataset, category in experiment.grouped(queries):
                group = [row(dataset, category, f"ref{i}", "reference") for i in range(34 if dataset == "mvtec" else 5)]
                refs.extend(group)
                old_refs.extend(reversed(group[:4]))
            refs.append(dict(cal, partition="reference"))
            refs.append(refs[0])
            heat.write_json(cohort / "manifest.json", queries)
            heat.write_json(cohort / "references.json", old_refs)
            geometry = dict(layers=[0], dino_sha=heat.sha256(dino_weights), image_size=32, patch_size=8,
                            dino_model_name="test", input_dim=8, eval_size=32, high_weight=.25, tile_fraction=.6, precision="fp32")
            heat.write_json(cohort / "config.json", dict(protocol=heat.PROTOCOL, calibration_ids=[cal["id"]],
                manifest_sha=heat.sha256(cohort / "manifest.json"), references_sha=heat.sha256(cohort / "references.json"), **geometry))
            old_hashes = {p.name: heat.sha256(p) for p in cohort.iterdir()}
            args = SimpleNamespace(work_dir=work, cohort_dir=cohort, data_roots="{}", dino_repo_dir=dino,
                dino_weights=dino_weights, clip_weights=clip_weights, layers="0", precision="fp32", dino_model_name="test",
                shards=2, seed=42, epochs=2, batch_size=2, image_size=32, patch_size=8, input_dim=8, feature_dim=4,
                hidden=8, eval_size=32, selection_size=16, query_chunk=8, bank_chunk=128, image_fpr=.05, pixel_fpr=.01,
                high_weight=.25, tile_fraction=.6, lr=.001)
            with patch.object(experiment, "normal_catalog", return_value=refs):
                experiment.prepare(args)
            experiment.prepare(args)  # A resume needs no new normal catalog scan.
            picked = heat.read_json(work / "references.json")
            self.assertEqual(len(picked["mvtec__x"]), 34)
            self.assertEqual([r["id"] for r in picked["mvtec__x"][:4]],
                             [r["id"] for r in old_refs if r["dataset"] == "mvtec"])
            self.assertNotIn(cal["id"], [r["id"] for r in picked["visa__a"]])
            anomaly = next(r for r in queries if r["dataset"] == "mvtec" and r["mask_path"])
            mask = Path(anomaly["mask_path"])
            hidden = mask.rename(mask.with_suffix(".hidden"))
            device = torch.device("cpu")
            states = rng.normal(size=(24, 2, 3, 6)).astype(np.float32)
            with patch.object(experiment, "FrozenDinoExtractor", FakeExtractor), patch.object(
                    experiment, "encode_text_bank", return_value=(None, states)):
                for shard in range(2):
                    experiment.run_features(work, shard, device, "source")
                experiment.train(work, device)
                for shard in range(2):
                    experiment.run_features(work, shard, device, "predictions")
            with self.assertRaises(FileNotFoundError):
                experiment.evaluate(work, 0)
            cfg, rows = experiment.cfg_and_rows(work)
            locked = experiment.lock_artifacts(work, cfg, rows, "predictions")
            self.assertEqual(len(locked["files"]), 7)
            hidden.rename(mask)
            with patch.object(experiment, "FrozenDinoExtractor", side_effect=AssertionError("unexpected re-encoding")):
                experiment.train(work, device)
                for shard in range(2):
                    experiment.run_features(work, shard, device, "predictions")
                    experiment.evaluate(work, shard)
            path = experiment.artifact_path(work, anomaly, "predictions")
            maps = experiment.artifact_read(path, locked["files"][anomaly["id"]])
            self.assertEqual(set(maps), set(experiment.METHODS))
            self.assertTrue((maps["full_hr"] <= maps["four_hr"] + 1e-6).all())
            self.assertTrue((maps["dual_hr"] + 1e-6 >= maps["full_hr"]).all())
            count = np.load(work / "banks/mvtec__x/local_0.npy", mmap_mode="r").shape[0]
            self.assertEqual(count, 34 * 4 * 16)
            output = build_report(work, .1)
            data = heat.read_json(output / "analysis.json")
            self.assertEqual(len(data["summary"]), 16)
            self.assertEqual(data["images"], 7)
            self.assertEqual(len(data["cases"]), 7)
            self.assertTrue(all(r["empty_masks"] == 1 for r in data["summary"] if r["dataset"] == "btad"))
            self.assertTrue(all(r["I_AUROC"] is None for r in data["summary"] if r["dataset"] == "ld"))
            with ZipFile(output / "full_memory_residual_report.zip") as archive:
                manifest = json.loads(archive.read("asset_manifest.json"))["files"]
                self.assertEqual(set(archive.namelist()), {*manifest, "asset_manifest.json"})
                self.assertTrue({"index.html", "gallery.html", "summary.csv", "per_image.csv"} <= manifest.keys())
                self.assertNotIn(b"__DATA__", archive.read("index.html"))
                self.assertIn(b'$("tables").hidden = true', archive.read("gallery.html"))
                for case in data["cases"]:
                    self.assertTrue(all(v in manifest for files in case["files"].values() for v in files.values()))
            self.assertEqual(old_hashes, {p.name: heat.sha256(p) for p in cohort.iterdir()})


if __name__ == "__main__":
    unittest.main()
