"""Small frozen cohort, two training heads and an offline report. No external weights."""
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

import coreset32_top1_study as study
import coreset32_residual_experiment as experiment
import full_memory_residual_experiment as base
import render_four_dataset_heatmaps as heat
from test_residual_text import FakeExtractor
from tools import coreset32_top1 as trainer
from tools.residual_text import image_geometry
from tools.residual_text_runtime import make_record


class Tiny(FakeExtractor):
    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        self.projection = self.projection.to(device)
        self.layers = cfg["layers"]
        self.model = torch.nn.Module()
        self.model.blocks = []
        self.model.patch_embed = torch.nn.Identity()
        self.tokens = {}

        def encode(images):
            rgb = torch.nn.functional.adaptive_avg_pool2d(images, (4, 4)).flatten(2).transpose(1, 2)
            for layer in self.layers:
                self.tokens[layer] = torch.cat((rgb, rgb.square(), rgb[:, :, :2]+layer), dim=2)

        self.model.forward = encode


def cohort(root):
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
        refs = [image(*key, f"reference{j}", "reference") for j in range(5)]
        original.extend(reversed(refs[:4]))
        train_catalog[key] = [(key[1], "good", r["image_path"], None) for r in refs]
    train_catalog["visa", "a"].append(("a", "good", cal["image_path"], None))
    heat.write_json(old / "manifest.json", rows)
    heat.write_json(old / "references.json", original)
    geometry = dict(layers=[0], dino_sha=heat.sha256(dino_weight), image_size=32, patch_size=8,
         dino_model_name="test", input_dim=8, eval_size=32, high_weight=.25, tile_fraction=.6, precision="fp32")
    heat.write_json(old / "config.json", dict(protocol=heat.PROTOCOL, calibration_ids=[cal["id"]],
        manifest_sha=heat.sha256(old / "manifest.json"), references_sha=heat.sha256(old / "references.json"), **geometry))
    args = SimpleNamespace(work_dir=work, cohort_dir=old, data_roots="{}", dino_repo_dir=dino,
        dino_weights=dino_weight, clip_weights=clip_weight, layers="0", precision="fp32", dino_model_name="test",
        shards=2, seed=42, epochs=2, batch_size=2, image_size=32, patch_size=8, input_dim=8, feature_dim=4,
        hidden=8, eval_size=32, selection_size=16, query_chunk=8, bank_chunk=16, image_fpr=.05, pixel_fpr=.01,
        high_weight=.25, tile_fraction=.6, lr=.001, normal_count=32, bank_budget=20, candidate_limit=28, projection_dim=4)
    device = torch.device("cpu")
    with experiment.runtime():
        with patch.object(experiment, "entries", side_effect=lambda ds, c, kind, *_:
                          train_catalog[ds, c] if kind == "TRAIN" else []):
            experiment.prepare(args)
        states = rng.normal(size=(24, 2, 3, 6)).astype(np.float32)
        with patch.object(base, "FrozenDinoExtractor", FakeExtractor), patch.object(
                base, "encode_text_bank", return_value=(None, states)):
            for shard in range(2):
                base.run_features(work, shard, device, "source")
            base.train(work, device)
            for shard in range(2):
                base.run_features(work, shard, device, "predictions")
        cfg, manifest = base.cfg_and_rows(work)
        base.lock_artifacts(work, cfg, manifest, "predictions")
        for shard in range(2):
            base.evaluate(work, shard)
    return SimpleNamespace(final_dir=work, work_dir=root/"study", directions_dir=root/"prior",
                           dino_repo_dir=dino, dino_weights=dino_weight, version="20261226_v01",
                           max_side=128, sample_fraction=.1, mode="train", max_batch=4, workers=2,
                           train_workers=0, target_gib=12., reserve_gib=3., query_chunk=64, cap=8.)


def smoke(root):
    torch.set_num_threads(1)
    args = cohort(root)
    parent = args.final_dir
    paper = heat.sha256(parent/"predictions_lock.json")
    cfg, decision, _, _, rows = study.final.locked_inputs(parent, paper)
    train, val, cal = base.source_parts(heat.read_json(parent/"manifest.json"), cfg["calibration_ids"])
    refs = heat.read_json(parent/"references.json")
    identity = dict(parent=paper, experiment_version="20261222_v01", code=heat.sha256(study.old.__file__),
                    replay=heat.sha256(study.old.replay.__file__), source_lock=decision["source_lock"])

    def checksums():
        return {p: heat.sha256(p) for p in parent.rglob("*") if p.is_file()}

    before = checksums()
    with patch.object(study.final, "PAPER_LOCK", paper), patch.object(base, "FrozenDinoExtractor", Tiny):
        previous = SimpleNamespace(**dict(vars(args), work_dir=args.directions_dir))
        lock = study.old.replay.cache(previous, cfg, decision, rows+val+cal, refs, identity)
        previous.version = identity["experiment_version"]
        prev_state = study.old.calibrate(previous, cfg, decision, val, cal, lock)
        with patch.object(study.fast, "configure_gpu", return_value=8.):
            # Stop after epoch 1, then ensure only epoch 2 is trained on restart.
            validate = trainer.validate
            calls = []

            def interrupt(*a, **kw):
                calls.append(1)
                if len(calls) == 2:
                    raise InterruptedError()
                return validate(*a, **kw)

            with patch.object(trainer, "validate", side_effect=interrupt):
                try:
                    study.run(args)
                except InterruptedError:
                    assert (args.work_dir/"training"/"last.pt").is_file()
                else:
                    raise AssertionError("The interrupted training test did not enter epoch 2")
                study.run(args)
                assert len(calls) == 3
        state = study.seal(args.work_dir, "source_decision")
        assert state["independent"] == prev_state["calibration"]["top1"]
        assert state["shared"] == prev_state["calibration"]["mean"]
        args.mode = "report"
        with patch.object(trainer, "fit", side_effect=AssertionError("Retrained")), patch.object(
                study.fast, "configure_gpu", side_effect=AssertionError("GPU on re-export")), patch.object(
                base, "load_selected", side_effect=AssertionError("Replayed on re-export")):
            study.run(args)
    assert before == checksums()
    return args.work_dir


class TopOneTests(unittest.TestCase):
    def test_loader_uses_main_thread_for_small_shared_memory(self):
        cfg = dict(image_size=512, patch_size=16, layers=[5, 11, 17, 23], batch_size=4, feature_dim=256)
        with patch.object(Path, "is_dir", return_value=True), patch.object(
                trainer.shutil, "disk_usage", return_value=SimpleNamespace(free=64*1024**2)):
            self.assertEqual(trainer.loader_workers(cfg, 2), 0)

    def test_signed_max_not_absolute_per_patch_gradient(self):
        raw = torch.full((1, 5, 24, 2, 2), -10.)
        raw[:, :, 8] = -1
        raw[:, :, 20, 1] = 2
        raw.requires_grad_()
        out = trainer.reduce_pairs(raw)
        self.assertTrue((out[..., 0, :] == -1).all() and (out[..., 1, :] == 2).all())
        out.sum().backward()
        self.assertEqual(torch.count_nonzero(raw.grad).item(), 20)
        self.assertTrue((raw.grad[:, :, 8, 0, :] == 1).all())
        self.assertTrue((raw.grad[:, :, 20, 1, :] == 1).all())

    def test_layer_order_and_annealing(self):
        cfg = dict(layers=[0, 1], feature_dim=4, seed=123, hidden=8)
        states = np.random.default_rng(3).normal(size=(24, 2, 3, 6)).astype(np.float32)
        heads = trainer.heads(cfg, states, "cpu")
        hard, soft = heads.values()
        x = torch.randn(2, 5, 2, 4, 4, 4)
        raw = study.old.replay.raw_directions(hard, {"residual": x}, torch.ones(2, 2))
        torch.testing.assert_close(hard(x)[0], raw.max(2, keepdim=True).values)
        soft.tau = trainer.temperature(1, 15)
        torch.testing.assert_close(soft(x)[0], ((raw/.2).softmax(2)*raw).sum(2, keepdim=True))
        torch.testing.assert_close(soft.eval()(x)[0], hard(x)[0])
        self.assertAlmostEqual(trainer.temperature(7, 15), .02)
        self.assertEqual(trainer.temperature(8, 15), 0.)

    def test_source_only_and_zero_lambda(self):
        with self.assertRaisesRegex(ValueError, "VisA"):
            study.source_selection(None, {}, {}, [dict(dataset="ld")], [dict(dataset="ld")], {}, {}, "")
        names, methods, selected = study.variants(dict.fromkeys(study.DESIGN, 0.))
        self.assertEqual(set(selected.values()), {"AD", "BD"})
        self.assertIn("B2_text", names)
        self.assertEqual(methods["B2"]["strength"], .1)
        with TemporaryDirectory() as temp:
            path = Path(temp)
            self.assertIsNone(study.cache.previous(path, {}, []))
            heat.write_json(path/"branch_lock.json", dict(identity={}, files={}))
            with self.assertRaisesRegex(ValueError, "Direction cache"):
                study.cache.previous(path, {"source_lock": "test"}, [])

    def test_calibration_is_the_only_difference_and_old_controls_match(self):
        boxes = base.normalized_boxes(image_geometry(49, 40, .6), (49, 40))
        raw = np.random.default_rng(45).random((5, 73, 4, 4), dtype=np.float32)
        previous = dict(scores=raw[:, :25], boxes=boxes)
        shared = dict(center=[[0., 0.]], scale=[[1., 1.]])
        independent = dict(center=[[0., 0.]], scale=[[.5, .5]])
        old_state = dict(beta=.25, temperature=.2, strength=.1,
                         calibration=dict(dict.fromkeys(study.old.ARMS, shared), top1=independent))
        old, _ = study.old.stitch(previous, old_state, 32)
        state = dict(shared=shared, independent=independent, beta=.25)
        for data in (dict(scores=raw, boxes=boxes), dict(scores=raw, boxes=boxes, previous=raw[:, :25])):
            channels = study.stitch(data, state, 32)
            for later, earlier in (("A0", "mean"), ("A1", "top1"), ("A3", "top3"), ("A4", "top5")):
                np.testing.assert_allclose(study.mix(channels, later, .1), old[earlier], atol=1e-6)
            np.testing.assert_allclose(channels["A1_text"], 2*channels["A2_text"], atol=1e-6)
            np.testing.assert_allclose(channels["B4_text"], channels["A2_text"], atol=1e-6)

    def test_missing_visA_features_are_recovered_in_new_directory_only(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as temp:
            args = cohort(Path(temp))
            cfg = heat.read_json(args.final_dir/"config.json")
            refs = heat.read_json(args.final_dir/"references.json")
            splits = base.source_parts(heat.read_json(args.final_dir/"manifest.json"), cfg["calibration_ids"])
            row = splits[0][0]
            path = base.artifact_path(args.final_dir, row, "source")
            with np.load(path) as original:
                expected = original["residual"]
            path.unlink()
            with patch.object(base, "FrozenDinoExtractor", FakeExtractor):
                data, fingerprint = study.cache.source_data(args, cfg, splits, refs, torch.device("cpu"))
            self.assertFalse(path.exists())
            np.testing.assert_allclose(data[0][0]["residual"].numpy(), expected)
            with patch.object(base, "FrozenDinoExtractor", side_effect=AssertionError("Recomputed on restart")):
                _, resumed = study.cache.source_data(args, cfg, splits, refs, torch.device("cpu"))
            self.assertEqual(resumed, fingerprint)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_joint_cuda_replay_resume_and_offline_report(self):
        with TemporaryDirectory() as temp:
            work = smoke(Path(temp))
            self.assertIsNotNone(heat.read_json(work/"experiment.json")["previous"])
            state = study.seal(work, "source_decision")
            self.assertEqual(state["training"]["snapshots"]["anneal"]["epoch"], 2)
            self.assertEqual(set(state["sweep"]), set(study.DESIGN))
            self.assertTrue(all(len(points) == 6 for points in state["sweep"].values()))
            self.assertEqual(len(heat.read_json(work/"target_lock.json")["files"]), 7)
            for dest in ["sample10_w128", "sample10_w128_r02"]:
                archive = work/"reports"/dest/"coreset32_top1_20261226_v01.zip"
                with ZipFile(archive) as bundle:
                    self.assertIsNone(bundle.testzip())
                    assets = json.loads(bundle.read("asset_manifest.json"))["files"]
                    self.assertEqual(set(bundle.namelist()), {*assets, "asset_manifest.json"})
                    self.assertEqual(sum(name.endswith("ranks.js") for name in assets), 7)
                    self.assertIn("results.js", assets)
                    self.assertIn("visA_sweep.csv", assets)
                    self.assertIn("training.csv", assets)
