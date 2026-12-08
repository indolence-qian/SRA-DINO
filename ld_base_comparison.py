#!/usr/bin/env python3
"""Frozen historical Base versus the two sealed LD distance/residual methods."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

import build_ld_distance_vs_residual as historical
from build_four_dataset_dashboard import evaluation_truth, write_entry
from build_patchcore_hr_report import csv_file
from evaluate_ld import ExistingNetwork, checkpoint_mode, resolve_checkpoint
import render_four_dataset_heatmaps as heat
from tools.patchcore_hr import image_diagnosis

REPO = Path(__file__).resolve().parent
PROTOCOL = "ld_historical_base_distance_residual_v1"
METHODS = {"base": "历史 CLIP+DINO Base", **historical.METHODS}
ARCHIVE = "ld_base_distance_residual.zip"
CODE = ("ld_base_comparison.py", "evaluate_ld.py", "tools/utils_up.py", "train_up.py", "train_mara.py",
        "dual_vlm.py", "utils.py", "Datasets/ld.py", "build_ld_distance_vs_residual.py",
        "build_four_dataset_dashboard.py", "tools/text_ablation.py", "tools/patchcore_hr.py",
        "residual_text_experiment.py", "tools/vlm_next_diagnostics.py")


def immutable(path, value):
    if path.exists():
        if heat.read_json(path) != value:
            raise ValueError(f"Sealed artifact changed: {path}; use a new WORK_DIR")
    else:
        heat.write_json(path, value)


def separate(output, *inputs):
    for source in inputs:
        if output == source or output in source.parents or source in output.parents:
            raise ValueError("WORK_DIR must be separate from all historical input directories")


def prepare(args):
    root, distance = args.work_dir.resolve(), args.distance_work_dir.resolve()
    inputs = historical.locked_inputs(distance)
    old, targets, _, old_lock, _, _ = inputs
    residual = (args.residual_work_dir or Path(old["base_work_dir"])).resolve()
    separate(root, distance, residual, Path(old["base_work_dir"]).resolve())
    if len(targets) != args.expected_images:
        raise ValueError(f"Expected {args.expected_images} LD test images, found {len(targets)}")
    # The comparison manifest already contains the exact original VisA normal CAL.
    source = [r for r in heat.read_json(distance / "manifest.json") if r["partition"] != "eval"]
    if (not source or any(r["dataset"] != "visa" or r["mask_path"] for r in source)
            or len({r["id"] for r in source + targets}) != len(source + targets)
            or {r["rgb_sha"] for r in source} & {r["rgb_sha"] for r in targets}):
        raise ValueError("Expected distinct original VisA normal CAL and LD TEST images")
    # Exact, previously documented Base epoch; never choose a checkpoint using LD scores.
    requested = args.base_ckpt or args.project_root / "checkpoint/base_visa_hfa3_20260908_225850/ckpt/14.pth"
    try:
        checkpoint = resolve_checkpoint(requested, "base")
    except (FileNotFoundError, ValueError) as error:
        raise FileNotFoundError(f"Historical Base not found at {requested}. Set BASE_CKPT to the actual Base file/ckpt directory.") from error
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if checkpoint_mode(payload) != "base":
        raise ValueError("Use the historical Base checkpoint, not a MARA checkpoint or a Flow/T3 head")
    settings = dict(image_size=old["eval_size"], hfa_setting=args.hfa_setting,
                    dino_model_name=args.dino_model_name, seed=args.seed,
                    dino_repo_dir=str(args.dino_repo_dir.resolve()),
                    dino_weights=str(args.dino_weights.resolve()), clip_weights=str(args.clip_weights.resolve()))
    if not (args.dino_repo_dir / "hubconf.py").is_file():
        raise FileNotFoundError("DINO_REPO_DIR must contain hubconf.py")
    cfg = dict(protocol=PROTOCOL, mode="base", weight_path=str(checkpoint), weight_sha256=heat.sha256(checkpoint),
               settings=settings, distance_work_dir=str(distance), residual_work_dir=str(residual),
               historical_lock_sha=old_lock, historical_threshold_sha=inputs[-1],
               manifest_sha=heat.sha256(distance / "manifest.json"), source=source, targets=targets,
               dino_sha=heat.sha256(args.dino_weights), clip_sha=heat.sha256(args.clip_weights),
               backbone_code=heat.fingerprint({p.relative_to(args.dino_repo_dir).as_posix(): heat.sha256(p)
                   for p in sorted(args.dino_repo_dir.rglob("*.py"))}),
               code={name: heat.sha256(REPO / name) for name in CODE},
               image_fpr=old["image_fpr"], pixel_fpr=old["pixel_fpr"],
               preprocessing="existing LD loader: square bilinear resize, ImageNet mean/std; no target labels",
               annotation_kind="bounding_box", image_score="maximum_pixel_probability")
    if root.exists() and not (root / "config.json").exists() and any(root.iterdir()):
        raise ValueError("Use a new or already initialized WORK_DIR")
    root.mkdir(parents=True, exist_ok=True)
    immutable(root / "config.json", cfg)
    print(f"Base: {checkpoint}\nSHA256: {cfg['weight_sha256']}\nCAL={len(source)}, LD TEST={len(targets)}", flush=True)
    return cfg, payload


def prediction_path(root, row):
    return root / ("predictions" if row["partition"] == "eval" else "calibration") / (heat.component(row["id"]) + ".npz")


def read_map(root, cfg, row):
    path = prediction_path(root, row)
    meta = heat.read_json(path.with_suffix(".json"))
    historical.require_hash(path, meta["sha"])
    if meta["identity"] != dict(config=heat.fingerprint(cfg), id=row["id"], image_sha=row["image_sha"]):
        raise ValueError(f"Prediction identity changed: {path}")
    with np.load(path, allow_pickle=False) as archive:
        value = archive["base"]
    side = cfg["settings"]["image_size"]
    if value.shape != (side, side) or not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
        raise ValueError(f"Invalid Base probability: {path}")
    return value


class ImageOnly(torch.utils.data.Dataset):
    """Match the existing LD image transform without opening target masks."""
    def __init__(self, rows, side):
        from torchvision import transforms
        self.rows, self.side = rows, side
        self.transform = transforms.Compose([transforms.Resize((side, side)), transforms.CenterCrop(side),
            transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        historical.require_hash(Path(row["image_path"]), row["image_sha"])
        with Image.open(row["image_path"]) as image:
            if image.size != tuple(row["native_size"]):
                raise ValueError("Original image geometry changed")
            tensor = self.transform(image.convert("RGB"))
        return dict(image=tensor, image_path=row["image_path"], mask=torch.zeros(1, self.side, self.side),
                    is_anomaly=0, index=index)


def infer(root, cfg, payload, args, predictor=None):
    """Resume per-image predictions, then seal all CAL/TEST bytes before evaluation."""
    rows = cfg["source"] + cfg["targets"]
    pending = []
    for row in rows:
        path = prediction_path(root, row)
        if path.with_suffix(".json").exists():
            read_map(root, cfg, row)
        else:
            pending.append(row)
    if pending:
        if (root / "predictions_lock.json").exists():
            raise ValueError("Sealed Base predictions are incomplete; restore them or use a new WORK_DIR")
        device = torch.device(args.device)
        torch.manual_seed(cfg["settings"]["seed"])
        if predictor is None:
            predictor = ExistingNetwork(cfg, payload, device)
            immutable(root / "runtime.json", predictor.runtime)
        loader = torch.utils.data.DataLoader(ImageOnly(pending, cfg["settings"]["image_size"]),
                    batch_size=args.batch_size, num_workers=args.workers, shuffle=False,
                    pin_memory=device.type == "cuda")
        for step, batch in enumerate(loader):
            with torch.inference_mode():
                values = np.asarray(predictor(batch, step)["base"], dtype=np.float32)
            expected = (len(batch["index"]), cfg["settings"]["image_size"], cfg["settings"]["image_size"])
            if values.shape != expected or not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                raise ValueError("Invalid Base prediction batch")
            for index, value in zip(batch["index"].tolist(), values):
                row = pending[index]
                path = prediction_path(root, row)
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".partial.npz")
                np.savez_compressed(temporary, base=value)
                temporary.replace(path)
                immutable(path.with_suffix(".json"), dict(sha=heat.sha256(path),
                    identity=dict(config=heat.fingerprint(cfg), id=row["id"], image_sha=row["image_sha"])))
            print(f"Base inference: {min((step+1)*args.batch_size, len(pending))}/{len(pending)} missing images", flush=True)
    files = {}
    for row in rows:
        read_map(root, cfg, row)
        path = prediction_path(root, row)
        for item in (path, path.with_suffix(".json")):
            files[item.relative_to(root).as_posix()] = heat.sha256(item)
    immutable(root / "predictions_lock.json", dict(config=heat.fingerprint(cfg), files=files))
    print("Base CAL/TEST predictions sealed; target masks have not been read by this stage", flush=True)


def verify(root, cfg):
    lock = heat.read_json(root / "predictions_lock.json")
    if lock["config"] != heat.fingerprint(cfg):
        raise ValueError("Base prediction lock does not match config")
    expected = {p.relative_to(root).as_posix() for r in cfg["source"] + cfg["targets"]
                for p in (prediction_path(root, r), prediction_path(root, r).with_suffix(".json"))}
    if set(lock["files"]) != expected:
        raise ValueError("Base prediction lock has incomplete coverage")
    for rel, sha in lock["files"].items():
        historical.require_hash(root / rel, sha)


def calibrate(root, cfg):
    images, pixels = [], []
    for row in cfg["source"]:
        value = read_map(root, cfg, row)
        images.append(float(value.max()))
        pixels.append(value.ravel()[::max(1, value.size//8192)])
    pixels = np.concatenate(pixels)
    return dict(image=float(np.quantile(images, 1-cfg["image_fpr"], method="higher")),
                pixel=float(np.quantile(pixels, 1-cfg["pixel_fpr"], method="higher")),
                display_scale=max(1e-6, float(np.quantile(pixels, .75)-np.quantile(pixels, .25))),
                normal_images=len(images))


def summarize(points, cases, target):
    result = []
    for method in METHODS:
        group = [p for p in points if p["method"] == method]
        counts = {k: sum(p[k] for p in group) for k in
                  ("images", "normal_images", "abnormal_images", "TP", "TN", "FP", "FN", "empty_masks")}
        row = dict(dataset="ld", method=method, categories=len(group), **counts,
                   image_FPR=counts["FP"]/counts["normal_images"] if counts["normal_images"] else None,
                   image_recall=counts["TP"]/counts["abnormal_images"] if counts["abnormal_images"] else None)
        for name in historical.METRICS:
            values = [p[name] for p in group if p[name] is not None]
            row[name] = sum(values)/len(values) if values else None
            row[name+"_valid_categories"] = len(values)
        result.append(dict(row, **historical.matched_budget(cases, method, target)))
    return result


def paired(cases, left, right):
    changes = Counter((c["metrics"][left]["outcome"], c["metrics"][right]["outcome"]) for c in cases)
    return dict(dataset="ld", left=left, right=right, recovered_FN=changes["FN", "TP"],
                new_FN=changes["TP", "FN"], resolved_FP=changes["FP", "TN"], new_FP=changes["TN", "FP"])


def sample_ids(rows, fraction):
    strata = defaultdict(list)
    for row in rows:
        strata[row["dataset"], row["category"], bool(row["mask_path"])].append(row)
    ids = set()
    for group in strata.values():
        group.sort(key=lambda r: (Path(r["image_path"]).name, r["id"]))
        n = max(1, math.ceil(len(group)*fraction))
        ids.update(group[min(len(group)-1, int((i+.5)*len(group)/n))]["id"] for i in range(n))
    return ids


def export_report(output, root, cfg, args):
    from tools.text_ablation import corrected_metrics
    inputs = historical.locked_inputs(Path(cfg["distance_work_dir"]))
    old, rows, lock, lock_sha, states, threshold_sha = inputs
    if (lock_sha != cfg["historical_lock_sha"] or threshold_sha != cfg["historical_threshold_sha"]
            or heat.sha256(Path(cfg["distance_work_dir"]) / "manifest.json") != cfg["manifest_sha"]
            or rows != cfg["targets"]):
        raise ValueError("Historical comparison input changed")
    native = historical.native_residual(Path(cfg["residual_work_dir"]), old, rows)
    states = {"base": calibrate(root, cfg), **states}
    immutable(root / "thresholds.json", states)
    selected = sample_ids(rows, args.sample_fraction)
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    points, cases, assets = [], [], set()
    verified = 0
    for category, group in sorted(groups.items()):
        metrics = heat.read_json(Path(cfg["distance_work_dir"]) / "metrics" / f"ld__{category}.json")
        hashes = {r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r in group}
        if metrics["identity"] != dict(fingerprint=lock["fingerprint"], prediction_lock_sha=lock_sha, mask_hashes=hashes):
            raise ValueError("Historical LD evaluation/GT changed")
        old_points = [p for p in metrics["metrics"] if p["method"] in historical.METHODS]
        if len(old_points) != 2 or {p["method"] for p in old_points} != set(historical.METHODS):
            raise ValueError("Missing historical method evaluation")
        masks, base_maps, category_cases = [], [], []
        for row in sorted(group, key=lambda r: (Path(r["image_path"]).name, r["id"])):
            maps, checked = historical.score_pair(Path(cfg["distance_work_dir"]), row, lock, old, threshold_sha, native)
            verified += checked
            maps = {"base": read_map(root, cfg, row), **maps}
            truth, mask_sha = evaluation_truth(row, old["eval_size"])
            if mask_sha != hashes[row["id"]]:
                raise ValueError("GT changed while evaluating")
            label = bool(row["mask_path"])
            diagnoses = {m: image_diagnosis(v, truth, label, states[m]["image"], states[m]["pixel"]) for m, v in maps.items()}
            if any(diagnoses[m] != metrics["cases"][row["id"]][m] for m in historical.METHODS):
                raise ValueError("Historical prediction differs from its original per-image metrics")
            files = historical.render(output, row, truth, maps, states, args.max_side) if row["id"] in selected else None
            if files:
                assets.update(output / files[k] for k in ("original", "gt"))
                assets.update(output / value for m in METHODS for value in files[m].values())
            case = dict(id=row["id"], dataset="ld", category=category, filename=Path(row["image_path"]).name,
                        label=label, annotation_kind="bounding_box", metrics=diagnoses, files=files)
            cases.append(case)
            category_cases.append(case)
            masks.append(truth)
            base_maps.append(maps["base"])
        labels = np.asarray([c["label"] for c in category_cases])
        point = corrected_metrics(np.stack(masks), np.stack(base_maps), labels, states["base"]["pixel"])
        counts = Counter(c["metrics"]["base"]["outcome"] for c in category_cases)
        dices = [c["metrics"]["base"]["dice"] for c in category_cases if c["metrics"]["base"]["dice"] is not None]
        normal, abnormal = int((~labels).sum()), int(labels.sum())
        point.update(dataset="ld", category=category, method="base", **{k: counts[k] for k in ("TP", "TN", "FP", "FN")},
                     images=len(group), normal_images=normal, abnormal_images=abnormal,
                     image_FPR=counts["FP"]/normal if normal else None, image_recall=counts["TP"]/abnormal if abnormal else None,
                     mean_dice=float(np.mean(dices)) if dices else None,
                     empty_masks=sum(c["metrics"]["base"]["empty_anomaly_mask"] for c in category_cases),
                     image_threshold=states["base"]["image"], pixel_threshold=states["base"]["pixel"], annotation_kind="bounding_box")
        for p in old_points:
            actual = Counter(c["metrics"][p["method"]]["outcome"] for c in category_cases)
            if p["images"] != len(group) or any(p[k] != actual[k] for k in ("TP", "TN", "FP", "FN")):
                raise ValueError("Historical category counts changed")
        points.extend([point, *old_points])
        print(f"Evaluated LD {category}: {len(group)} images; 3 methods", flush=True)
    pairs = [paired(cases, "base", right) for right in historical.METHODS]
    summary = summarize(points, cases, cfg["image_fpr"])
    flat = [dict({k: c[k] for k in ("id", "dataset", "category", "filename", "label", "annotation_kind")},
                 method=m, in_gallery=c["files"] is not None, **c["metrics"][m]) for c in cases for m in METHODS]
    for name, records in (("summary.csv", summary), ("per_category.csv", points), ("per_image.csv", flat), ("paired.csv", pairs)):
        csv_file(output / name, records)
    data = dict(methods=METHODS, summary=summary, categories=points, cases=cases, paired=pairs, thresholds=states,
                images=len(rows), gallery_images=len(selected), sample_fraction=args.sample_fraction,
                render_max_side=args.max_side,
                image_fpr=cfg["image_fpr"], pixel_fpr=cfg["pixel_fpr"], native_verified=verified,
                provenance=dict(config_sha=heat.sha256(root / "config.json"), base_checkpoint=cfg["weight_path"],
                    base_sha256=cfg["weight_sha256"], base_prediction_lock_sha=heat.sha256(root / "predictions_lock.json"),
                    comparison_lock_sha256=lock_sha, residual_lock_sha256=old["baseline_lock_sha"],
                    calibration_ids=[r["id"] for r in cfg["source"]], eval_size=old["eval_size"],
                    note="Existing plain Base forward; two historical methods use HR and target normal references. System comparison, not a single-factor ablation."))
    heat.write_json(output / "analysis.json", data)
    heat.write_json(output / "run_config.json", cfg)
    heat.write_json(output / "thresholds.json", states)
    if (root / "runtime.json").is_file():
        heat.write_json(output / "base_runtime.json", heat.read_json(root / "runtime.json"))
    template = (REPO / "asset/ld_base_comparison.html").read_text(encoding="utf-8")
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    for name, target, gallery in (("index.html", "memN_coreset", "false"), ("base_vs_distance.html", "memN_coreset", "false"),
                                  ("base_vs_residual.html", "v1_visual", "false"), ("gallery.html", "memN_coreset", "true")):
        (output / name).write_text(template.replace("__DATA__", encoded).replace("__RIGHT__", target)
                                 .replace("__GALLERY_ONLY__", gallery), encoding="utf-8")
    write_entry(output / "HTML_ANALYSIS.html", "index.html")
    assets.update(p for p in output.iterdir() if p.is_file())
    heat.pack_assets(output, ARCHIVE, assets)


def report(root, cfg, args):
    verify(root, cfg)
    if args.report_dir:
        output = args.report_dir.resolve()
    else:
        output = root / "reports" / ("sample" + format(args.sample_fraction*100, ".8g").replace(".", "p"))
    # Reports may be children of this new run, never of either historical input.
    separate(output, Path(cfg["distance_work_dir"]), Path(cfg["residual_work_dir"]))
    if output == root or output in root.parents or output in (root / "calibration", root / "predictions"):
        raise ValueError("Use a distinct report directory")
    if output.exists():
        manifest = heat.read_json(output / "asset_manifest.json")
        data = heat.read_json(output / "analysis.json")
        if (data["provenance"]["config_sha"] != heat.sha256(root / "config.json")
                or data["provenance"]["base_prediction_lock_sha"] != heat.sha256(root / "predictions_lock.json")
                or data["sample_fraction"] != args.sample_fraction or data["render_max_side"] != args.max_side):
            raise ValueError("Existing report differs; choose a new REPORT_DIR")
        for rel, sha in manifest["files"].items():
            historical.require_hash(output / rel, sha)
        if not (output / ARCHIVE).is_file():
            raise FileNotFoundError("Existing report ZIP is missing; use a new REPORT_DIR")
        print(f"Reused verified completed report: {output}", flush=True)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".ld-base-report-", dir=output.parent) as temporary:
            stage = Path(temporary) / "report"
            stage.mkdir()
            export_report(stage, root, cfg, args)
            stage.rename(output)
    print(f"HTML: {output/'index.html'}\nBase vs distance: {output/'base_vs_distance.html'}\n"
          f"Base vs residual: {output/'base_vs_residual.html'}\nZIP: {output/ARCHIVE}", flush=True)
    return output


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("run", "report", "check"), default="run")
    p.add_argument("--project-root", type=Path, default=REPO)
    p.add_argument("--distance-work-dir", type=Path, required=True)
    p.add_argument("--residual-work-dir", type=Path)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--report-dir", type=Path)
    p.add_argument("--base-ckpt", type=Path)
    p.add_argument("--dino-repo-dir", type=Path)
    p.add_argument("--dino-weights", type=Path)
    p.add_argument("--clip-weights", type=Path)
    p.add_argument("--dino-model-name", default="dinov3_vitl16")
    p.add_argument("--hfa-setting", default="hfa3")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--expected-images", type=int, default=251)
    p.add_argument("--sample-fraction", type=float, default=.1)
    p.add_argument("--max-side", type=int, default=512)
    return p


def main():
    args = parser().parse_args()
    if (not math.isfinite(args.sample_fraction) or not 0 < args.sample_fraction <= 1
            or args.max_side < 64 or args.batch_size < 1 or args.workers < 0 or args.expected_images < 1):
        raise ValueError("Invalid sample fraction, image/batch size or worker count")
    root = args.work_dir.resolve()
    if args.mode == "report":
        cfg = heat.read_json(root / "config.json")
        if cfg["protocol"] != PROTOCOL:
            raise ValueError("Not an LD Base comparison run")
    else:
        args.dino_repo_dir = args.dino_repo_dir or args.project_root / "dinov3"
        args.dino_weights = args.dino_weights or args.project_root / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
        args.clip_weights = args.clip_weights or args.project_root / "CLIP/ckpt/ViT-L-14-336px.pt"
        cfg, payload = prepare(args)
        if args.mode == "check":
            return
        infer(root, cfg, payload, args)
    report(root, cfg, args)


if __name__ == "__main__":
    main()
