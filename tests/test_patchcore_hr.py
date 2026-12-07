"""HR normal-memory controls and real frozen-head integration on tiny data."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

import patchcore_hr_experiment as app
import build_patchcore_hr_report as report
import render_four_dataset_heatmaps as heat
from tools.patchcore_hr import METHODS, make_bank, nearest_distance, select_indices, score_views, image_diagnosis
from tools.residual_text import nearest_residual, fuse_views
from tools.residual_text_runtime import make_record
import test_four_dataset_training as baseline_tests
import test_residual_text as previous


class MemoryCoreTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)

    def test_exact_chunked_distance_matches_residual_length_and_dense_search(self):
        q = F.normalize(torch.randn(13, 8), dim=-1)
        b = F.normalize(torch.randn(29, 8), dim=-1)
        actual = nearest_distance(q, b, 3, 4)
        self.assertTrue(torch.allclose(actual, torch.cdist(q, b).min(1).values, atol=1e-6))
        _, distance, _ = nearest_residual(q[None], b[None], 3, 4)
        self.assertTrue(torch.allclose(actual, distance[0], atol=1e-6))
        self.assertTrue(torch.allclose(actual, nearest_distance(q, b, 99, 99), atol=1e-6))
        more = torch.cat([b, q])
        self.assertTrue((nearest_distance(q, more) <= actual+1e-6).all())

    def test_coreset_is_unique_deterministic_and_keeps_original_vectors(self):
        x = F.normalize(torch.randn(90, 8), dim=-1)
        a = select_indices(x, 12, "coreset", 7, 60, 4, "cpu")
        b = select_indices(x, 12, "coreset", 7, 60, 4, "cpu")
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(len(np.unique(a)), 12)
        self.assertTrue(((a >= 0) & (a < len(x))).all())
        random = select_indices(x, 12, "random", 7, 60, 4, "cpu")
        self.assertEqual(len(np.unique(random)), 12)
        with self.assertRaisesRegex(ValueError, "Candidate limit"):
            select_indices(x, 12, "coreset", 7, 8, 4, "cpu")

    def test_memory_budgets_and_hr_global_local_separation(self):
        x = F.normalize(torch.randn(8, 5, 2, 4, 8), dim=-1)
        cfg = dict(bank_budget=10, candidate_limit=24, projection_dim=4, image_size=16, patch_size=8,
                   layers=[0, 1], input_dim=8, query_chunk=2, bank_chunk=3, eval_size=8, high_weight=.25)
        arrays, audit = make_bank(x, METHODS[3], cfg, 42, "cpu")
        self.assertEqual(len(audit), 4)
        self.assertEqual(sum(r["selected"] for r in audit), 20)
        self.assertTrue(all(sum(r["source_image_counts"]) == r["selected"] and len(r["source_image_counts"]) == 4 for r in audit))
        banks = {f"{scale}_{layer}": np.repeat(np.eye(8, dtype=np.float32)[[0 if scale == 'global' else 1]], 3, axis=0)
                 for scale in ("global", "local") for layer in range(2)}
        query = torch.zeros(5, 2, 4, 8)
        query[0, ..., 0] = 1
        query[1:, ..., 1] = 1
        boxes = np.asarray([[0,0,1,1],[0,0,.6,.6],[.4,0,1,.6],[0,.4,.6,1],[.4,.4,1,1]], np.float32)
        score = score_views(query, boxes, banks, cfg, "cpu")
        self.assertTrue(np.allclose(score, 0, atol=1e-6))
        query[1:, ..., 1] = 0
        query[1:, ..., 0] = 1
        score = score_views(query, boxes, banks, cfg, "cpu")
        self.assertTrue(np.allclose(score, .25*np.sqrt(2), atol=1e-6))
        with self.assertRaisesRegex(ValueError, "four local"):
            score_views(query[:1], boxes[:1], banks, cfg, "cpu")

    def test_image_and_pixel_thresholds_and_empty_anomaly_labels_are_separate(self):
        values = np.ones((4, 4), np.float32)
        values[0, 0] = 3
        truth = np.zeros((4, 4), bool)
        case = image_diagnosis(values, truth, False, 4., .5)
        self.assertEqual(case["outcome"], "TN")
        self.assertEqual(case["background_fpr"], 1.)
        case = image_diagnosis(values, truth, True, 4., .5)
        self.assertEqual(case["outcome"], "FN")
        self.assertTrue(case["empty_anomaly_mask"])
        self.assertIsNone(case["dice"])

    def test_output_must_not_overlap_original_experiment(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / 'baseline'
            base.mkdir()
            sentinel = base / 'original.txt'
            sentinel.write_text('sealed original', encoding='utf-8')
            for output in (base, base / 'nested', base.parent):
                args = app.parser().parse_args(['--stage', 'prepare', '--base-work-dir', str(base), '--work-dir', str(output)])
                with self.assertRaisesRegex(ValueError, 'separate WORK_DIR'):
                    app.prepare(args, [])
                self.assertEqual(sentinel.read_text(encoding='utf-8'), 'sealed original')


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.fixture = baseline_tests.WorkflowTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        fixture = self.fixture
        fixture.args.reference_count = 4
        rng = np.random.default_rng(123)
        groups = app.grouped(fixture.catalog[0])
        references = app.grouped(fixture.catalog[1])
        for key in groups:
            count = len(references[key])
            for index in range(count, 6):
                path = fixture.fixture.base / f"extra_{key[0]}_{key[1]}_{index}.png"
                Image.fromarray(rng.integers(20, 200, (48, 64, 3), np.uint8)).save(path)
                fixture.catalog[1].append(make_record(*key, path, None, "reference"))
        fixture.prepare_source()
        for kind in ("density", "text"):
            fixture.args.kind = kind
            baseline_tests.app.delegate(fixture.args, "train")
        baseline_tests.app.delegate(fixture.args, "select")
        fixture.args.partition = "eval"
        fixture.export()
        for shard in range(fixture.args.num_shards):
            fixture.args.shard_id = shard
            baseline_tests.app.delegate(fixture.args, "predict")
        baseline_tests.app.delegate(fixture.args, "lock_predictions")
        self.args = app.parser().parse_args(["--stage", "prepare", "--device", "cpu",
            "--base-work-dir", str(fixture.root), "--work-dir", str(fixture.root.parent / "memory_comparison"),
            "--normal-count", "6", "--bank-budget", "10", "--candidate-limit", "32",
            "--projection-dim", "4", "--num-shards", "2", "--max-side", "128"])
        self.root = Path(self.args.work_dir)

    def test_complete_locked_comparison_uses_actual_frozen_heads_and_portable_html(self):
        before = {p: heat.sha256(p) for p in self.fixture.root.rglob('*') if p.is_file()}
        masks = {}
        for row in self.fixture.catalog[0]:
            if row["partition"] == "eval" and row["mask_path"]:
                path = Path(row["mask_path"])
                masks[path] = path.read_bytes()
                path.unlink()
        cfg = app.prepare(self.args, self.fixture.catalog[1])
        references = heat.read_json(self.root / "normal_references.json")
        old = app.grouped(heat.read_json(self.fixture.root / "references.json"))
        for key, values in references.items():
            self.assertEqual(values[:4], old[tuple(key.split('__'))])
            self.assertEqual(len(values), 6)
        with self.assertRaises(FileNotFoundError):
            app.evaluate(self.args)
        # Real tiny Flow/Text heads, no mocked source calibration predictor.
        with patch.object(app, "FrozenDinoExtractor", previous.FakeExtractor):
            thresholds = app.calibrate(self.args)
            for shard in range(2):
                self.args.shard_id = shard
                app.predict(self.args)
        self.assertEqual(set(thresholds), {m["id"] for m in METHODS})
        app.lock_predictions(self.args)  # target masks are still absent
        for path, content in masks.items():
            path.write_bytes(content)
        for shard in range(2):
            self.args.shard_id = shard
            app.evaluate(self.args)
        output, data = report.build_report(self.args)
        self.assertEqual(len(data["datasets"]), 4*len(METHODS))
        ld = next(p for p in data["categories"] if p["dataset"] == "ld")
        self.assertIsNone(ld["I_AUROC"])
        self.assertIsNone(ld["image_FPR"])
        self.assertTrue(any(p["empty_masks"] for p in data["categories"] if p["dataset"] == "btad"))
        _, targets, original_folder, original_lock, _, _ = heat.load_run(self.fixture.root, 42)
        old_cfg = heat.read_json(self.fixture.root / "config.json")
        for row in targets:
            baseline = heat.load_scores(row, old_cfg, original_folder, original_lock)
            new = app.read_prediction(self.root / 'predictions' / (row['id']+'.npz'), cfg)
            self.assertTrue(np.array_equal(baseline['visual'], new['v1_visual']))
            self.assertTrue(np.array_equal(baseline['full'], new['v1_full']))
        for point in data['categories']:
            if point['method'].startswith('v1_'):
                normal_rows = [r for r in targets if r['dataset'] == point['dataset'] and r['category'] == point['category'] and not r['mask_path']]
                expected_fp = sum(float(heat.load_scores(r, old_cfg, original_folder, original_lock)[point['method'].removeprefix('v1_')].max())
                                  >= cfg['baseline_pixel_thresholds'][point['method'].removeprefix('v1_')] for r in normal_rows)
                self.assertEqual(point['legacy_pixel_threshold_FP'], expected_fp)
        # Resume must not create an encoder or retrain a head.
        with patch.object(app, "FrozenDinoExtractor", side_effect=AssertionError('Unexpected re-encoding')):
            app.calibrate(self.args)
            for shard in range(2):
                self.args.shard_id = shard
                app.predict(self.args)
            app.lock_predictions(self.args)
        archive_path = self.root / 'patchcore_hr_comparison_html.zip'
        with zipfile.ZipFile(archive_path) as archive, tempfile.TemporaryDirectory() as temp:
            moved = Path(temp) / 'moved offline report'
            archive.extractall(moved)
            self.assertIsNone(archive.testzip())
            self.assertFalse(any(name.endswith(('.npz', '.pt', '.pth')) for name in archive.namelist()))
            manifest = heat.read_json(moved / 'asset_manifest.json')
            for name, expected in manifest['files'].items():
                self.assertEqual(heat.sha256(moved / name), expected)
            for row in data['cases']:
                for name in report.flatten_assets(row['files']):
                    self.assertIn(name, manifest['files'])
                    with Image.open(moved / name) as image:
                        image.verify()
            text = (moved / 'index.html').read_text(encoding='utf-8')
            self.assertIn('r.dataset===state.dataset', text)
            self.assertNotIn('fetch(', text)
            self.assertNotIn('__PATCHCORE_HR_DATA__', text)
        self.assertEqual(before, {path: heat.sha256(path) for path in before})
        # LD-specific report renders every paired image and is read-only on both runs.
        import build_ld_distance_vs_residual as ld_report
        expected_ld = sum(r['dataset'] == 'ld' for r in targets)
        memory_before = {p: heat.sha256(p) for p in self.root.rglob('*') if p.is_file()}
        paired = ld_report.build(self.root, self.fixture.root, self.root.parent / 'LD full', expected=expected_ld)
        audit = heat.read_json(paired / 'analysis.json')
        self.assertEqual(audit['images'], expected_ld)
        self.assertEqual(audit['native_verified'], expected_ld)
        self.assertTrue(all(p['I_AUROC'] is None for p in audit['summary']))
        self.assertEqual(len(audit['cases']), expected_ld)
        with zipfile.ZipFile(paired / ld_report.ARCHIVE) as archive, tempfile.TemporaryDirectory() as temp:
            moved = Path(temp) / 'relocated LD report'
            archive.extractall(moved)
            assets = heat.read_json(moved / 'asset_manifest.json')['files']
            self.assertEqual(set(archive.namelist()), {*assets, 'asset_manifest.json'})
            self.assertIn('index.html', assets)
            for case in audit['cases']:
                names = [case['files'][k] for k in ('original', 'gt')]
                names.extend(n for method in ld_report.METHODS for n in case['files'][method].values())
                self.assertEqual(len(names), 8)
                for name in names:
                    self.assertEqual(heat.sha256(moved / name), assets[name])
            index = (moved / 'index.html').read_text(encoding='utf-8')
            self.assertNotIn('__DATA__', index)
            self.assertNotIn('fetch(', index)
        fallback = ld_report.build(self.root, self.root.parent / 'original-unavailable',
                                   self.root.parent / 'LD sealed copy', expected=expected_ld)
        self.assertEqual(heat.read_json(fallback / 'analysis.json')['native_verified'], 0)
        self.assertEqual(before, {path: heat.sha256(path) for path in before})
        self.assertEqual(memory_before, {path: heat.sha256(path) for path in memory_before})
        # Locks must reject modified maps even if all GT is still available.
        path = self.root / 'predictions' / (targets[0]['id']+'.npz')
        with path.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed'):
            app.verify_predictions(self.root, cfg)

    def test_normal_pool_leakage_changed_config_and_memory_tampering_are_rejected(self):
        bad = copy.deepcopy(self.fixture.catalog[1])
        for row in bad:
            if row['dataset'] == 'btad':
                row['mask_path'] = 'not-normal'
        with self.assertRaisesRegex(ValueError, 'normal TRAIN'):
            app.prepare(self.args, bad)
        # A mislabeled duplicate of a query must never increase normal coverage.
        candidate = copy.deepcopy(next(r for r in self.fixture.catalog[0] if r['dataset'] == 'btad'))
        candidate.update(partition='reference', mask_path=None)
        self.args.normal_count = 7
        cfg = app.prepare(self.args, self.fixture.catalog[1]+[candidate])
        selected = heat.read_json(self.root / 'normal_references.json')['btad__target']
        self.assertEqual(len(selected), 6)
        self.assertNotIn(candidate['rgb_sha'], [r['rgb_sha'] for r in selected])
        self.args.bank_budget = 9
        with self.assertRaisesRegex(ValueError, 'NEW WORK_DIR'):
            app.prepare(self.args, self.fixture.catalog[1]+[candidate])
        self.args.bank_budget = 10
        with patch.object(app, 'FrozenDinoExtractor', previous.FakeExtractor):
            app.calibrate(self.args)
        path = next((self.root / 'banks').rglob('memN_coreset.npz'))
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed'):
            app.verify_calibration(self.root, cfg)


@unittest.skipUnless(previous.BASH, 'Set SRA_TEST_BASH to native Bash on Windows')
class ShellTests(unittest.TestCase):
    def run_script(self, **overrides):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copyfile(app.REPO / 'run_patchcore_hr_comparison.sh', root / 'run.sh')
            (root / 'runtime').write_text('#!/usr/bin/env bash\necho "GPU=${CUDA_VISIBLE_DEVICES:-CPU} ARGS=$*"\n[[ "$*" != *"${FAIL_STAGE:-NEVER}"* ]]\n', encoding='utf-8', newline='\n')
            (root / 'flock').write_text('#!/usr/bin/env bash\nexit 0\n', encoding='utf-8', newline='\n')
            for name in ('runtime', 'flock'):
                (root / name).chmod(0o755)
            env = os.environ.copy()
            env.update(TRAIN_PYTHON='./runtime', BASE_WORK_DIR='./old run', WORK_DIR='./new run', GPU_IDS='0,1')
            env.update(overrides)
            env['PATH'] = str(root)+os.pathsep+str(Path(previous.BASH).parent)+os.pathsep+env.get('PATH', '')
            return subprocess.run([previous.BASH, 'run.sh'], cwd=root, env=env, capture_output=True, text=True, timeout=45)

    def test_source_before_target_lock_before_gt_and_report_always_last(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        text = result.stdout
        self.assertLess(text.index('--stage calibrate'), text.index('--stage predict'))
        self.assertLess(text.index('--stage lock'), text.index('--stage evaluate'))
        self.assertLess(text.rindex('--stage evaluate'), text.index('--stage report'))
        for value in ('--normal-count 32', '--bank-budget 4096', '--sample-fraction 0.1', 'GPU=1', './old run'):
            self.assertIn(value, text)
        self.assertNotIn('--stage train', text)
        result = self.run_script(FAIL_STAGE='--stage predict')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('--stage evaluate', result.stdout)
        self.assertNotIn('--stage report', result.stdout)
        result = self.run_script(PIPELINE_MODE='report')
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertNotIn('--stage prepare', result.stdout)
        self.assertIn('--stage report', result.stdout)
        self.assertNotEqual(self.run_script(GPU_IDS='0,0').returncode, 0)


if __name__ == '__main__':
    unittest.main()
