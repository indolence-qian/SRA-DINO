"""Tiny real-file integration: frozen prediction recovery, three-method report and locks."""
from collections import Counter
from pathlib import Path
import os
import subprocess
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image
import torch

import ld_base_comparison as app
import render_four_dataset_heatmaps as heat
from tools.patchcore_hr import image_diagnosis
from tools.residual_text_runtime import make_record
from tools.text_ablation import corrected_metrics


class BaseComparisonTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.distance = self.root / "historical_distance"
        self.distance.mkdir()
        self.residual = self.root / "historical_residual"
        self.residual.mkdir()
        self.work = self.root / "new_comparison"
        self.rng = np.random.default_rng(32)
        self.side = 32
        self.sources = [self.image("visa", "source", f"cal_{i}", False, "train") for i in range(4)]
        self.targets = []
        for category in ("gear_teeth", "shaft_cam26", "shaft_cam5", "shaft_cam9"):
            for i in range(8 if category == "gear_teeth" else 3):
                positive = category == "shaft_cam5" or i % 2 == 1
                self.targets.append(self.image("ld", category, f"query_{i}", positive, "eval",
                                               empty=(category == "shaft_cam9" and positive)))
        self.historical_fixture()
        project = self.root / "project"
        ckpt = project / "checkpoint/base_visa_hfa3_20260908_225850/ckpt/14.pth"
        ckpt.parent.mkdir(parents=True)
        torch.save({k: {} for k in ("cls_token_adapter", "patch_token_adapter", "prompt_adapter", "prompt_learner")}, ckpt)
        (project / "dinov3").mkdir()
        (project / "dinov3/hubconf.py").write_text("# test backbone", encoding="utf-8")
        self.args = app.parser().parse_args(["--project-root", str(project), "--distance-work-dir", str(self.distance),
            "--residual-work-dir", str(self.residual), "--work-dir", str(self.work),
            "--device", "cpu", "--workers", "0", "--expected-images", str(len(self.targets)), "--max-side", "64"])
        self.args.dino_repo_dir = project / "dinov3"
        self.args.dino_weights = self.args.clip_weights = ckpt

    def image(self, dataset, category, stem, positive, partition, empty=False):
        folder = self.root / "images" / dataset / category
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (stem + ".png")
        Image.fromarray(self.rng.integers(10, 220, (40, 48, 3), dtype=np.uint8)).save(path)
        mask = None
        if positive:
            truth = np.zeros((40, 48), np.uint8)
            if not empty:
                truth[10:22, 18:30] = 255
            mask = folder / (stem + "_mask.png")
            Image.fromarray(truth).save(mask)
        return make_record(dataset, category, path, mask, partition)

    def historical_fixture(self):
        manifest = self.sources + self.targets
        heat.write_json(self.distance / "manifest.json", manifest)
        cfg = dict(protocol=app.historical.distance.PROTOCOL, eval_size=32, seed=42, horizon=15,
                   base_work_dir=str(self.residual), baseline_lock_sha="native-lock",
                   image_fpr=.05, pixel_fpr=.01, manifest_sha=heat.sha256(self.distance / "manifest.json"))
        heat.write_json(self.distance / "config.json", cfg)
        fp = heat.fingerprint(cfg)
        states = {m: dict(image=.8, pixel=.6, display_scale=.15, normal_images=4) for m in app.historical.METHODS}
        heat.write_json(self.distance / "thresholds.json", states)
        threshold_sha = heat.sha256(self.distance / "thresholds.json")
        heat.write_json(self.distance / "calibration/locked.json", dict(fingerprint=fp, thresholds_sha=threshold_sha))
        files = {}
        grouped = {}
        for row in self.targets:
            truth, _ = app.evaluation_truth(row, self.side)
            values = self.rng.uniform(.1, .7, (32, 32)).astype(np.float32) + truth * .2
            maps = {"v1_visual": values.astype(np.float32), "memN_coreset": (values*.8).astype(np.float32)}
            path = self.distance / "predictions" / (row["id"] + ".npz")
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path, **maps)
            heat.write_json(path.with_suffix(".json"), dict(sha=heat.sha256(path),
                identity=dict(fingerprint=fp, thresholds_sha=threshold_sha)))
            for p in (path, path.with_suffix(".json")):
                files[p.relative_to(self.distance).as_posix()] = heat.sha256(p)
            grouped.setdefault(row["category"], []).append((row, truth, maps))
        lock = dict(fingerprint=fp, ids=[r["id"] for r in self.targets], methods=list(app.historical.METHODS),
                    calibration_sha=heat.sha256(self.distance / "calibration/locked.json"), files=files)
        heat.write_json(self.distance / "predictions/locked.json", lock)
        for category, group in grouped.items():
            labels = np.asarray([bool(r["mask_path"]) for r, _, _ in group])
            cases = {r["id"]: {m: image_diagnosis(maps[m], truth, bool(r["mask_path"]), .8, .6)
                                for m in app.historical.METHODS} for r, truth, maps in group}
            points = []
            for method in app.historical.METHODS:
                point = corrected_metrics(np.stack([truth for _, truth, _ in group]),
                    np.stack([maps[method] for _, _, maps in group]), labels, .6)
                counts = Counter(c[method]["outcome"] for c in cases.values())
                dices = [c[method]["dice"] for c in cases.values() if c[method]["dice"] is not None]
                normal, abnormal = int((~labels).sum()), int(labels.sum())
                point.update(dataset="ld", category=category, method=method, images=len(group),
                    normal_images=normal, abnormal_images=abnormal,
                    **{k: counts[k] for k in ("TP", "TN", "FP", "FN")},
                    image_FPR=counts["FP"]/normal if normal else None,
                    image_recall=counts["TP"]/abnormal if abnormal else None,
                    mean_dice=float(np.mean(dices)) if dices else None,
                    empty_masks=sum(c[method]["empty_anomaly_mask"] for c in cases.values()))
                points.append(point)
            heat.write_json(self.distance / "metrics" / f"ld__{category}.json", dict(
                identity=dict(fingerprint=fp, prediction_lock_sha=heat.sha256(self.distance / "predictions/locked.json"),
                    mask_hashes={r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r, _, _ in group}),
                metrics=points, cases=cases))

    def predictor(self, batch, index):
        self.assertFalse(bool(batch["mask"].any()))
        self.assertFalse(bool(batch["is_anomaly"].any()))
        return dict(base=torch.sigmoid(batch["image"].mean(1)).numpy())

    def prepare_infer(self):
        cfg, payload = app.prepare(self.args)
        app.infer(self.work, cfg, payload, self.args, self.predictor)
        return cfg

    def test_complete_three_method_report_no_target_gt_before_lock_and_resume(self):
        before = {p: heat.sha256(p) for p in self.distance.rglob("*") if p.is_file()}
        removed = {Path(r["mask_path"]): Path(r["mask_path"]).read_bytes() for r in self.targets if r["mask_path"]}
        for path in removed:
            path.unlink()
        cfg = self.prepare_infer()
        for path, content in removed.items():
            path.write_bytes(content)
        def fail(*a):
            raise AssertionError("Completed Base predictions were recomputed")
        app.infer(self.work, cfg, {}, self.args, fail)
        output = app.report(self.work, cfg, self.args)
        data = heat.read_json(output / "analysis.json")
        self.assertEqual(set(data["methods"]), {"base", "v1_visual", "memN_coreset"})
        self.assertEqual(data["images"], len(self.targets))
        self.assertEqual(len(data["cases"]), len(self.targets))
        self.assertLess(data["gallery_images"], data["images"])
        self.assertEqual(len(data["paired"]), 2)
        self.assertEqual(data["thresholds"]["base"]["normal_images"], 4)
        for point in data["categories"]:
            if point["category"] == "shaft_cam5":
                self.assertIsNone(point["I_AUROC"])
        empty = next(c for c in data["cases"] if c["category"] == "shaft_cam9" and c["label"])
        self.assertTrue(empty["metrics"]["base"]["empty_anomaly_mask"])
        self.assertIsNone(empty["metrics"]["base"]["dice"])
        original = heat.read_json(self.distance / "metrics/ld__gear_teeth.json")["metrics"]
        self.assertEqual([p for p in data["categories"] if p["category"] == "gear_teeth" and p["method"] != "base"], original)
        with zipfile.ZipFile(output / app.ARCHIVE) as archive:
            names = set(archive.namelist())
            self.assertTrue({"index.html", "base_vs_distance.html", "base_vs_residual.html", "gallery.html",
                             "asset_manifest.json", "run_config.json", "thresholds.json"} <= names)
            manifest = heat.read_json(output / "asset_manifest.json")
            self.assertTrue(set(manifest["files"]) <= names)
            self.assertFalse(any(name.startswith(("/", "../")) for name in names))
            for case in data["cases"]:
                if case["files"]:
                    self.assertIn(case["files"]["base"]["overlay"], names)
        self.assertEqual({p: heat.sha256(p) for p in before}, before)
        self.assertEqual(app.report(self.work, cfg, self.args), output)
        with (self.work / "predictions" / (self.targets[0]["id"] + ".npz")).open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "changed"):
            app.report(self.work, cfg, self.args)

    def test_different_checkpoint_or_source_and_historical_tampering_fail(self):
        cfg = self.prepare_infer()
        checkpoint = Path(cfg["weight_path"])
        checkpoint.write_bytes(checkpoint.read_bytes() + b"different checkpoint")
        with self.assertRaisesRegex(ValueError, "changed"):
            app.prepare(self.args)
        row = self.targets[0]
        path = self.distance / "predictions" / (row["id"] + ".npz")
        path.write_bytes(path.read_bytes() + b"changed historical map")
        with self.assertRaisesRegex(ValueError, "changed"):
            app.report(self.work, cfg, self.args)

    def test_preprocessing_matches_existing_ld_transform_and_sampling_is_stratified(self):
        from torchvision import transforms
        row = self.targets[0]
        image = app.ImageOnly([row], self.side)[0]
        transform = transforms.Compose([transforms.Resize((self.side, self.side)), transforms.CenterCrop(self.side),
            transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        with Image.open(row["image_path"]) as source:
            self.assertTrue(torch.equal(image["image"], transform(source.convert("RGB"))))
        selected = app.sample_ids(self.targets, .1)
        strata = {(r["category"], bool(r["mask_path"])) for r in self.targets if r["id"] in selected}
        self.assertEqual(strata, {(r["category"], bool(r["mask_path"])) for r in self.targets})
        self.assertEqual(selected, app.sample_ids(list(reversed(self.targets)), .1))
        with self.assertRaisesRegex(ValueError, "separate"):
            app.separate(self.distance / "child", self.distance)


@unittest.skipUnless(os.environ.get("SRA_TEST_BASH"), "Set SRA_TEST_BASH for the server wrapper smoke test")
class ShellTests(unittest.TestCase):
    def test_original_project_paths_append_logging_and_failure_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = root / "project with spaces"
            project.mkdir()
            for name, content in (("flock", "#!/usr/bin/env bash\nexit 0\n"),
                    ("runtime", '#!/usr/bin/env bash\nprintf "ARG=%s\\n" "$@"\nexit "${FAIL_CODE:-0}"\n')):
                path = root / name
                path.write_text(content, encoding="utf-8", newline="\n")
                path.chmod(0o755)
            bash = os.environ["SRA_TEST_BASH"]
            env = os.environ.copy()
            env.update(PROJECT_ROOT=str(project), TRAIN_PYTHON=(root / "runtime").as_posix(),
                       BASE_CKPT="/weights with spaces/14.pth", PIPELINE_MODE="check", GPU_ID="1")
            env.pop("RUN_LOG_PATH", None)
            env["PATH"] = str(root) + os.pathsep + str(Path(bash).parent) + os.pathsep + env.get("PATH", "")
            command = [bash, str(app.REPO / "run_ld_base_comparison.sh")]
            first = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            log = project / "logs/ld_base_comparison.log"
            content = log.read_text(encoding="utf-8")
            self.assertIn("ARG=/weights with spaces/14.pth", content)
            self.assertIn("ARG=check", content)
            self.assertIn("ARG=--project-root", content)
            env["FAIL_CODE"] = "7"
            second = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(second.returncode, 7, second.stdout + second.stderr)
            self.assertTrue(log.read_text(encoding="utf-8").startswith(content))
            self.assertGreater(log.stat().st_size, len(content.encode("utf-8")))


if __name__ == "__main__":
    unittest.main()
