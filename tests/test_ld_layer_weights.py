import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

import ld_layer_weights as pilot
import build_ld_layer_weights_report as reports
from tools.ld_layer_study import (BLOCKS, METHODS, WEIGHTS, classify, comparisons, match_test_images,
                                  sample, select_panel, thresholds, weighted_maps)
from tools.prepare_ld_dataset import box_mask, read_boxes
from tools.residual_text_runtime import make_record
from tools.residual_text import image_geometry
from tools.reference_highres import fixed_projection

frozen, core, heat = pilot.frozen, pilot.core, pilot.heat


class ToyDino:
    """Deterministic tokens indexed by the actual block, independent of hook order."""
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        self.projection = fixed_projection(8, 4, cfg["seed"])

    def views(self, image):
        tiles = image_geometry(*image.size)
        result = []
        for n in range(5):
            seed = int(np.asarray(image).sum()) + n * 100
            result.append(torch.stack([torch.nn.functional.normalize(torch.randn(
                16, 8, generator=torch.Generator().manual_seed(seed + layer)), dim=-1)
                for layer in self.cfg["layers"]]))
        return result, tiles

    def close(self):
        pass


def fixture(root):
    """Small paper-shaped archive with one cached CAL item, one missing, and genuine CPU retrieval."""
    parent, data, work = root / "paper", root / "data", root / "pilot"
    data.mkdir(parents=True)
    parent.mkdir()
    rng = np.random.default_rng(24)
    manifest = []

    def record(dataset, partition, n, labels=()):
        image = data / f"{dataset}_{partition}_{n}.jpg"
        Image.fromarray(rng.integers(0, 255, (54, 80, 3), dtype=np.uint8)).save(image)
        mask = None
        if partition == "eval":
            label = image.with_suffix(".txt")
            label.write_text("".join(f"{i} 0.5 0.5 0.3 0.25\n" for i in labels))
            boxes = read_boxes(label, [80, 54])
            if set(labels) - {5}:
                mask = image.with_suffix(".png")
                Image.fromarray(box_mask([80, 54], boxes)).save(mask)
        r = make_record(dataset, "test", image, mask, partition)
        if partition == "eval":
            manifest.append(dict(category="test", split="test", native_size=r["native_size"], group=f"g{n}",
                image_sha256=r["image_sha"], rgb_sha256=r["rgb_sha"], label_sha256=heat.sha256(label),
                mask_sha256=heat.sha256(mask) if mask else None, mask_path=mask.name if mask else None,
                image_path=image.name, label_path=label.name, is_anomaly=int(bool(mask)), boxes=boxes))
        return r

    cal = [record("visa", "train", i) for i in range(2)]
    types = [[2], [6], [2, 6], [2], [0], [3], [4], [0, 4], [], [], [5], [1], [2, 3], [4, 5]]
    targets = [record("ld", "eval", n, ids) for n, ids in enumerate(types)]
    refs = {ds + "__test": [record(ds, "reference", n) for n in range(5)] for ds in ("visa", "ld")}
    heat.write_json(data / "manifest.json", manifest)
    heat.write_json(parent / "manifest.json", cal + targets)
    heat.write_json(parent / "references.json", refs)
    cfg = dict(layers=[5, 11, 17, 23], image_size=32, eval_size=32, patch_size=8, seed=42, tile_fraction=.6,
        data_seed=42, high_weight=.25, input_dim=8, feature_dim=4, query_chunk=64, bank_chunk=64, hidden=8,
        bank_budget=24, projection_dim=4, candidate_limit=28, protocol=core.PROTOCOL,
        calibration_ids=[r["id"] for r in cal], image_fpr=.05, pixel_fpr=.01, dino_model_name="dinov3_vitl16",
        backbone_code=frozen.backbone_hash(data), manifest_sha=heat.sha256(parent / "manifest.json"),
        references_sha=heat.sha256(parent / "references.json"))
    heat.write_json(parent / "config.json", cfg)
    source = {}
    dino = ToyDino(cfg, torch.device("cpu"))
    for key, rows in frozen.grouped(cal + targets).items():
        bank = core.bank_for(parent, cfg, key, refs["__".join(key)], dino)
        for row in rows:
            features, pixels = frozen.query_views(dino, row)
            residual, distances, four = core.residual_views(features, bank, dino.projection, cfg)
            boxes = frozen.normalized_boxes(pixels, row["native_size"])
            if row["dataset"] == "visa":
                path = frozen.artifact_path(parent, row, "source")
                if row == cal[0]:
                    frozen.atomic_npz(path, residual=residual.numpy(), distance=distances.numpy(), boxes=boxes)
                source[row["id"]] = heat.sha256(path) if path.exists() else "unused"
            else:
                values = frozen.fuse_views(distances.mean(1, keepdim=True)[None],
                                           torch.tensor(boxes)[None], 32)[0, 0].numpy()
                frozen.atomic_npz(frozen.artifact_path(parent, row, "predictions"),
                                  full_hr=values, dual_hr=values + .03, dual_global=values, four_hr=values)
    fp = heat.fingerprint(cfg)
    heat.write_json(parent / "source_lock.json", dict(identity=dict(config=fp, decision=None), files=source))
    states = rng.normal(size=(24, 2, 3, 8)).astype(np.float32)
    frozen.atomic_npz(parent / "text_bank.npz", paired_states=states)
    text_hash = heat.sha256(parent / "text_bank.npz")
    heat.write_json(parent / "text_bank.json", dict(config=fp, sha=text_hash))
    torch.save(dict(state_dict=frozen.new_head(cfg, states, "cpu").state_dict()), parent / "t3_selected.pt")
    thresholds = {k: dict(normal_images=2, image=1., pixel=.9, display_scale=.1) for k in core.METHODS}
    decision = dict(config=fp, thresholds=thresholds, snapshot_sha=heat.sha256(parent / "t3_selected.pt"),
                    source_lock=heat.sha256(parent / "source_lock.json"), prompt_sha=text_hash, text_strength=.1,
                    rms=[[1., 1.]] * 4, text_calibration=dict(center=[[0., 0.]], scale=[[1., 1.]]))
    heat.write_json(parent / "decision.json", decision)
    lock = dict(identity=dict(config=fp, decision=heat.sha256(parent / "decision.json")),
                files={r["id"]: heat.sha256(frozen.artifact_path(parent, r, "predictions")) for r in targets})
    heat.write_json(parent / "predictions_lock.json", lock)
    return SimpleNamespace(work_dir=work, final_dir=parent, ld_root=data, layer_report_dir=None, mode="run",
                           device="cpu", seed=42, dino_repo_dir=data, dino_weights=data / "fake",
                           structure_ids={2, 6}, appearance_ids={0, 3, 4}, max_side=128, sample_fraction=.1)


class LayerStudy(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_groups_and_seed_independence_of_input_order(self):
        for ids, group in [([], "normal"), ([0], "appearance"), ([3, 4], "appearance"),
                           ([2, 6], "structure"), ([2, 5], "nuisance"), ([5], "nuisance"),
                           ([0, 6], "mixed_or_other"), ([1], "mixed_or_other")]:
            self.assertEqual(classify(set(ids), {2, 6}, {0, 3, 4}), group)
        rows = [dict(id=f"{k}-{n}", capture=f"{k}-{n//2}", kind=k)
                for k in ("normal", "structure", "appearance") for n in range(12)]
        chosen = sample(rows, 42)
        self.assertEqual(chosen, sample(rows[::-1], 42))
        self.assertNotEqual(chosen, sample(rows, 43))
        self.assertEqual(len({r["capture"] for r in chosen}), 10)
        with self.assertRaises(ValueError):
            sample(rows[:12], 42)

    def test_file_identity_is_stable_across_rgb_metadata_and_label_encoding(self):
        with TemporaryDirectory() as temp:
            args = fixture(Path(temp))
            manifest = args.ld_root / "manifest.json"
            rows = heat.read_json(manifest)
            targets = heat.read_json(args.final_dir / "manifest.json")
            params = args.ld_root, targets, args.seed, args.structure_ids, args.appearance_ids
            expected, audit = select_panel(*params)
            self.assertEqual(audit["rgb_differences"], [])
            rows[0]["rgb_sha256"] = "a" * 64
            for row in rows:
                row["is_anomaly"] = str(row["is_anomaly"])
            heat.write_json(manifest, rows[::-1])
            panel, audit = select_panel(*params)
            self.assertEqual(expected, panel)
            self.assertEqual(audit["verified_files"], len(rows))
            self.assertEqual(len(audit["rgb_differences"]), 1)
            self.assertEqual(audit["rgb_differences"][0]["image_sha"], rows[0]["image_sha256"])
            args.mode, args.device = "check", "cuda:0"
            sha = heat.sha256(args.final_dir / "predictions_lock.json")
            output = io.StringIO()
            with patch.object(pilot.paper, "PAPER_LOCK", sha), redirect_stdout(output), \
                    patch.object(pilot, "compute", side_effect=AssertionError("unexpected inference")):
                pilot.run(args)
            self.assertIn("LD preflight passed", output.getvalue())
            self.assertIn("RGB metadata differences=1", output.getvalue())
            self.assertFalse(args.work_dir.exists())

    def test_cohort_failure_identifies_field_and_rejects_replaced_bytes(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            path = root / "original.jpg"
            Image.new("RGB", (32, 24), "white").save(path)
            target = make_record("ld", "gear_teeth", path, None, "eval")
            item = dict(split="test", category=target["category"], image_path=path.name,
                        image_sha256=target["image_sha"], rgb_sha256=target["rgb_sha"],
                        native_size=[32, 24], mask_path=None, is_anomaly=0)
            for field, value in (("category", "wrong"), ("native_size", [24, 32]), ("is_anomaly", 1),
                                 ("mask_path", "unexpected.png"), ("image_sha256", "b" * 64)):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field + ".*original.jpg"):
                    match_test_images(root, [target], [{**item, field: value}])
            with self.assertRaisesRegex(ValueError, "Duplicate LD test image"):
                match_test_images(root, [target], [item, item])
            with self.assertRaisesRegex(ValueError, "Incomplete LD TEST.*original.jpg"):
                match_test_images(root, [target], [])
            with self.assertRaisesRegex(ValueError, "unique image_sha"):
                match_test_images(root, [target, target], [item])
            # Even if a replacement has the same filename, dimensions and copied RGB metadata,
            # it must match both the exported manifest and the locked paper digest.
            Image.new("RGB", (32, 24), "black").save(path)
            with self.assertRaisesRegex(ValueError, "image_sha256 mismatch.*original.jpg"):
                match_test_images(root, [target], [item])
            item["image_sha256"] = heat.sha256(path)
            with self.assertRaisesRegex(ValueError, "image_sha mismatch.*original.jpg.*paper="):
                match_test_images(root, [target], [item])

    def test_weight_geometry_and_fixed_bonus(self):
        cfg = dict(image_size=32, patch_size=8, eval_size=32, high_weight=.25)
        x = np.broadcast_to(np.arange(5, dtype=np.float32)[None, :, None, None], (5, 5, 4, 4)).copy()
        boxes = frozen.normalized_boxes(image_geometry(80, 54), (80, 54))
        visual = weighted_maps(x, boxes, cfg, "cpu")
        self.assertEqual(BLOCKS[0], 1)
        for name, weights in WEIGHTS.items():
            self.assertEqual(sum(weights), 100)
            np.testing.assert_allclose(visual[name], np.dot(np.arange(5), weights)/100, atol=1e-6)
        sealed = dict(full_hr=visual["equal"], dual_hr=visual["equal"] + .04)
        result = comparisons(visual, None, sealed)
        self.assertIs(result["dual_equal"], sealed["dual_hr"])
        np.testing.assert_allclose(result["dual_early"] - result["early"], .04, atol=1e-6)
        with self.assertRaises(ValueError):
            thresholds([(dict(dataset="ld"), result)], cfg, {})

    def test_layer_cache_selects_physical_blocks_and_checks_provenance(self):
        with TemporaryDirectory() as temp:
            export = Path(temp)
            heat.write_json(export / "analysis.json", dict(provenance=dict(final_prediction_lock_sha256="parent")))
            heat.write_json(export / "dino_layer_analysis.json", dict(blocks=list(range(1, 25)),
                            cases=[dict(id="query", scores="scores.npz")]))
            path = export / "scores.npz"
            boxes = frozen.normalized_boxes(image_geometry(80, 54), (80, 54))
            values = np.broadcast_to(np.arange(24)[None, :, None, None], (5, 24, 4, 4))
            frozen.atomic_npz(path, boxes=boxes, layers=np.arange(24), patch_distances=values)
            heat.write_json(export / "asset_manifest.json",
                            dict(files={p.name: heat.sha256(p) for p in export.iterdir()}))
            with self.assertRaisesRegex(ValueError, "different parent"):
                pilot.load_layer_index(export, "wrong")
            index = pilot.load_layer_index(export, "parent")
            args = (index["query"], dict(id="query", native_size=[80, 54]), dict(tile_fraction=.6))
            distances, _ = pilot.cached_layers(*args)
            self.assertEqual(distances[0, :, 0, 0].tolist(), [0, 5, 11, 17, 23])
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Changed artifact"):
                pilot.cached_layers(*args)

    def test_pilot_resume_report_relocation_and_tamper(self):
        with TemporaryDirectory() as temp:
            args = fixture(Path(temp))
            manifest = args.ld_root / "manifest.json"
            rows = heat.read_json(manifest)
            rows[0]["rgb_sha256"] = "c" * 64
            heat.write_json(manifest, rows)
            root = args.final_dir
            snapshot = {p: heat.sha256(p) for p in root.rglob("*") if p.is_file()}
            sha = heat.sha256(root / "predictions_lock.json")
            with patch.object(pilot.paper, "PAPER_LOCK", sha), patch.object(frozen, "FrozenDinoExtractor", ToyDino):
                output = pilot.run(args)
                d = heat.read_json(output / "analysis.json")
                self.assertEqual(len(d["cases"]), 10)
                self.assertEqual(d["selection"]["selected"], dict(structure=4, appearance=4, normal=2))
                self.assertLess(d["max_error"], 1e-5)
                self.assertEqual(len(METHODS), 13)
                self.assertEqual(d["sampling"]["selected"], 2)
                self.assertTrue(all(r["I_AUROC"] is None for r in d["summary"] if r["scope"] == "kind"))
                with ZipFile(output / reports.ARCHIVE) as archive:
                    hashes = json.loads(archive.read("asset_manifest.json"))["files"]
                    self.assertEqual(set(archive.namelist()), set(hashes) | {"asset_manifest.json"})
                    for path, expected in hashes.items():
                        self.assertEqual(hashlib.sha256(archive.read(path)).hexdigest(), expected)
                    self.assertNotIn(b"__DATA__", archive.read("gallery.html"))
                    self.assertEqual(len(json.loads(archive.read("sampling.json"))["panel"]["rgb_differences"]), 1)
                    for case in d["cases"]:
                        for name, value in case["files"].items():
                            for path in value.values() if isinstance(value, dict) else [value]:
                                self.assertIn(path, hashes)
                args.mode = "report"
                with patch.object(frozen, "FrozenDinoExtractor", side_effect=AssertionError("recomputed")):
                    second = pilot.run(args)
                    self.assertNotEqual(output, second)
                    self.assertEqual(heat.sha256(output / "index.html"), heat.sha256(second / "index.html"))
                self.assertEqual(snapshot, {p: heat.sha256(p) for p in root.rglob("*") if p.is_file()})
                path = next((args.work_dir / "predictions").glob("*.npz"))
                path.write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "Changed artifact"):
                    pilot.run(args)


if __name__ == "__main__":
    unittest.main()
