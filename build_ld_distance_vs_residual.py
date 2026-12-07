#!/usr/bin/env python3
"""Render every LD test prediction from the sealed HR distance / v1 visual comparison."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from build_four_dataset_dashboard import evaluation_truth, write_entry
from build_patchcore_hr_report import csv_file
import patchcore_hr_experiment as distance
import render_four_dataset_heatmaps as heat
from tools.patchcore_hr import image_diagnosis


METHODS = {"v1_visual": "残差＋Flow（无文本增量）", "memN_coreset": "扩展 Coreset 库 · 最近邻距离"}
ARCHIVED_LOCK = "d6ab2ca31fb30334d5643ca45604f02116f5d222457717776e3e8426faadd38b"
ARCHIVE = "ld_distance_vs_residual_full.zip"
TEMPLATE = Path(__file__).resolve().parent / "asset" / "ld_distance_vs_residual.html"
METRICS = ("I_AUROC", "I_AP", "P_AUROC", "P_AP", "PRO_exact", "F1_best", "mean_dice",
           "background_FPR_source_threshold", "pixel_recall_source_threshold")


def require_hash(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing sealed file: {path}. Restore the original artifact; no training is run.")
    if heat.sha256(path) != expected:
        raise ValueError(f"Sealed file changed: {path}")


def locked_inputs(root):
    cfg = heat.read_json(root / "config.json")
    if cfg["protocol"] != distance.PROTOCOL:
        raise ValueError("DISTANCE_WORK_DIR is not the HR PatchCore-style comparison")
    lock_path = root / "predictions" / "locked.json"
    lock = heat.read_json(lock_path)
    lock_sha = heat.sha256(lock_path)
    require_hash(root / "manifest.json", cfg["manifest_sha"])
    rows = [r for r in heat.read_json(root / "manifest.json") if r["partition"] == "eval"]
    ids = {r["id"] for r in rows}
    if (len(ids) != len(rows) or set(lock["ids"]) != ids
            or len(lock["ids"]) != len(ids) or not set(METHODS) <= set(lock["methods"])
            or lock["fingerprint"] != heat.fingerprint(cfg)):
        raise ValueError("Invalid comparison prediction lock")
    calibration = root / "calibration" / "locked.json"
    require_hash(calibration, lock["calibration_sha"])
    state_lock = heat.read_json(calibration)
    if state_lock["fingerprint"] != lock["fingerprint"]:
        raise ValueError("Calibration lock does not match comparison predictions")
    require_hash(root / "thresholds.json", state_lock["thresholds_sha"])
    states = {m: v for m, v in heat.read_json(root / "thresholds.json").items() if m in METHODS}
    if (set(states) != set(METHODS)
            or any(not all(math.isfinite(s[k]) for k in ("image", "pixel", "display_scale"))
                   or s["display_scale"] <= 0 for s in states.values())):
        raise ValueError("Missing or invalid original calibration")
    return cfg, [r for r in rows if r["dataset"] == "ld"], lock, lock_sha, states, state_lock["thresholds_sha"]


def native_residual(root, cfg, ld_rows):
    lock_path = root / "predictions" / f"seed{cfg['seed']}" / f"through{cfg['horizon']}" / "locked.json"
    if not lock_path.is_file():
        print("Native residual lock not available; using the original residual map copied into the comparison lock.", flush=True)
        return None
    for filename, name in (("config.json", "baseline_config_sha"), ("manifest.json", "baseline_manifest_sha")):
        require_hash(root / filename, cfg[name])
    require_hash(lock_path, cfg["baseline_lock_sha"])
    old_cfg, rows, folder, lock, _, _ = heat.load_run(root, cfg["seed"], cfg["horizon"])
    if old_cfg["eval_size"] != cfg["eval_size"] or {r["id"]: r for r in rows if r["dataset"] == "ld"} != {r["id"]: r for r in ld_rows}:
        raise ValueError("Original residual and comparison LD manifests do not match")
    return folder, lock


def score_pair(root, row, lock, cfg, threshold_sha, native):
    ident = heat.component(row["id"])
    rel = f"predictions/{ident}"
    npz, sidecar = root / (rel + ".npz"), root / (rel + ".json")
    files = lock["files"]
    if rel + ".npz" not in files or rel + ".json" not in files:
        raise ValueError(f"LD query missing from comparison lock: {ident}")
    require_hash(npz, files[rel + ".npz"])
    require_hash(sidecar, files[rel + ".json"])
    meta = heat.read_json(sidecar)
    if (meta["sha"] != files[rel + ".npz"] or meta["identity"]["fingerprint"] != lock["fingerprint"]
            or meta["identity"]["thresholds_sha"] != threshold_sha):
        raise ValueError(f"Prediction metadata does not match comparison lock: {ident}")
    with np.load(npz, allow_pickle=False) as arrays:
        maps = {m: arrays[m] for m in METHODS}
    if any(v.shape != (cfg["eval_size"],) * 2 or not np.isfinite(v).all() for v in maps.values()):
        raise ValueError(f"Invalid LD maps: {npz}")
    original_verified = False
    if native:
        folder, old_lock = native
        path = folder / f"{ident}.npz"
        if path.is_file() and path.with_suffix(".json").is_file():
            old = heat.load_scores(row, cfg, folder, old_lock)["visual"]
            if not np.array_equal(old, maps["v1_visual"]):
                raise ValueError(f"Residual map differs from its sealed original: {ident}")
            original_verified = True
    return maps, original_verified


def render(output, row, truth, maps, states, max_side):
    require_hash(Path(row["image_path"]), row["image_sha"])
    folder = output / "images" / heat.component(row["category"]) / heat.component(row["id"])
    folder.mkdir(parents=True)
    with Image.open(row["image_path"]) as image:
        if image.size != tuple(row["native_size"]):
            raise ValueError(f"Original image geometry changed: {row['id']}")
        size = heat.thumbnail_size(image.size, max_side)
        original = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)

    def save(image, name):
        path = folder / name
        image.save(path)
        return path.relative_to(output).as_posix()

    files = {"original": save(original, "original.jpg"), "gt": save(Image.fromarray(
        truth.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST), "gt.png")}
    for method, values in maps.items():
        state = states[method]
        shown = 1 / (1 + np.exp(-np.clip((values - state["pixel"]) / state["display_scale"], -60, 60)))
        shown = np.asarray(Image.fromarray(shown).resize(size, Image.Resampling.BILINEAR))
        color = Image.fromarray(heat.jet(shown))
        predicted = values > state["pixel"]
        errors = np.zeros((*truth.shape, 3), np.uint8)
        errors[predicted & truth] = (30, 180, 105)
        errors[predicted & ~truth] = (239, 68, 68)
        errors[~predicted & truth] = (55, 120, 245)
        errors = np.asarray(Image.fromarray(errors).resize(size, Image.Resampling.NEAREST))
        pixels = np.asarray(original).copy()
        active = errors.any(-1)
        pixels[active] = (.35 * pixels[active] + .65 * errors[active]).astype(np.uint8)
        files[method] = dict(heatmap=save(color, method + "_heatmap.png"),
                             overlay=save(Image.blend(original, color, .45), method + "_overlay.jpg"),
                             errors=save(Image.fromarray(pixels), method + "_errors.jpg"))
    return files


def matched_budget(cases, method, target):
    normal = sorted((c["metrics"][method]["score"] for c in cases if not c["label"]), reverse=True)
    abnormal = [c["metrics"][method]["score"] for c in cases if c["label"]]
    if not normal:
        return dict(matched_budget=None, matched_fp=None, matched_fpr=None, matched_recall=None)
    budget = min(len(normal) - 1, math.floor(target * len(normal)))
    threshold = normal[budget]
    fp = sum(x > threshold for x in normal)
    return dict(matched_budget=budget, matched_fp=fp, matched_fpr=fp/len(normal),
                matched_recall=sum(x > threshold for x in abnormal)/len(abnormal) if abnormal else None)


def summarize(points, cases, target):
    result = []
    for method in METHODS:
        group = [p for p in points if p["method"] == method]
        counts = {k: sum(r[k] for r in group) for k in ("images", "normal_images", "abnormal_images", "TP", "TN", "FP", "FN", "empty_masks")}
        row = dict(dataset="ld", method=method, categories=len(group), **counts,
                   image_FPR=counts["FP"]/counts["normal_images"] if counts["normal_images"] else None,
                   image_recall=counts["TP"]/counts["abnormal_images"] if counts["abnormal_images"] else None)
        for metric in METRICS:
            valid = [r[metric] for r in group if r[metric] is not None]
            row[metric] = sum(valid)/len(valid) if valid else None
            row[metric + "_valid_categories"] = len(valid)
        result.append(dict(row, **matched_budget(cases, method, target)))
    return result


def export_report(output, distance_root, residual_root, max_side, inputs, native):
    cfg, rows, lock, lock_sha, states, threshold_sha = inputs
    groups = defaultdict(list)
    for row in rows:
        groups[heat.component(row["category"])].append(row)
    cases, points, assets = [], [], set()
    native_count = 0
    for category, group in sorted(groups.items()):
        info = heat.read_json(distance_root / "metrics" / f"ld__{category}.json")
        mask_hashes = {r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r in group}
        if info["identity"] != dict(fingerprint=lock["fingerprint"], prediction_lock_sha=lock_sha, mask_hashes=mask_hashes):
            raise ValueError(f"LD metrics do not match prediction lock and GT: {category}")
        category_points = [p for p in info["metrics"] if p["method"] in METHODS]
        if len(category_points) != len(METHODS) or {p["method"] for p in category_points} != set(METHODS) or set(info["cases"]) != set(mask_hashes):
            raise ValueError(f"Incomplete LD evaluation: {category}")
        category_cases = []
        for row in sorted(group, key=lambda r: (Path(r["image_path"]).name, r["id"])):
            maps, verified = score_pair(distance_root, row, lock, cfg, threshold_sha, native)
            native_count += verified
            truth, mask_sha = evaluation_truth(row, cfg["eval_size"])
            if mask_sha != mask_hashes[row["id"]]:
                raise ValueError(f"LD GT changed during rendering: {row['id']}")
            label = bool(row["mask_path"])
            diagnostics = {m: image_diagnosis(v, truth, label, states[m]["image"], states[m]["pixel"]) for m, v in maps.items()}
            for m, result in diagnostics.items():
                if result != info["cases"][row["id"]][m]:
                    raise ValueError(f"LD per-image metrics do not match the sealed map: {row['id']}/{m}")
            files = render(output, row, truth, maps, states, max_side)
            assets.update(output / files[k] for k in ("original", "gt"))
            assets.update(output / name for m in METHODS for name in files[m].values())
            category_cases.append(dict(id=row["id"], dataset="ld", category=category, filename=Path(row["image_path"]).name,
                                       label=label, annotation_kind="bounding_box", metrics=diagnostics, files=files))
        for point in category_points:
            outcomes = Counter(c["metrics"][point["method"]]["outcome"] for c in category_cases)
            if (point["images"] != len(category_cases) or any(point[k] != outcomes[k] for k in ("TP", "TN", "FP", "FN"))):
                raise ValueError(f"LD category counts do not match the full paired cohort: {category}")
        points.extend(category_points)
        cases.extend(category_cases)
        print(f"LD {category}: {len(category_cases)} rendered; total {len(cases)}/{len(rows)}", flush=True)

    summary = summarize(points, cases, cfg["image_fpr"])
    changes = Counter((c["metrics"]["v1_visual"]["outcome"], c["metrics"]["memN_coreset"]["outcome"]) for c in cases)
    paired = dict(dataset="ld", recovered_FN=changes["FN", "TP"], new_FN=changes["TP", "FN"],
                  resolved_FP=changes["FP", "TN"], new_FP=changes["TN", "FP"])
    flat = [dict({k: c[k] for k in ("id", "dataset", "category", "filename", "label", "annotation_kind")}, method=m, **c["metrics"][m])
            for c in cases for m in METHODS]
    for filename, records in (("summary.csv", summary), ("per_category.csv", points), ("per_image.csv", flat), ("paired.csv", [paired])):
        csv_file(output / filename, records)
    data = dict(methods=METHODS, summary=summary, categories=points, paired=paired, cases=cases,
                thresholds=states, image_fpr=cfg["image_fpr"], pixel_fpr=cfg["pixel_fpr"],
                images=len(rows), native_verified=native_count, legacy_archive=(lock_sha == ARCHIVED_LOCK),
                provenance=dict(distance_work_dir=str(distance_root), residual_work_dir=str(residual_root),
                                comparison_lock_sha256=lock_sha, residual_lock_sha256=cfg["baseline_lock_sha"],
                                seed=cfg["seed"], horizon=cfg["horizon"], eval_size=cfg["eval_size"],
                                render_max_side=max_side, sample_fraction=1.0))
    heat.write_json(output / "analysis.json", data)
    template = TEMPLATE.read_text(encoding="utf-8")
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    for filename, gallery_only in (("index.html", "false"), ("gallery.html", "true")):
        (output / filename).write_text(template.replace("__GALLERY_ONLY__", gallery_only).replace("__DATA__", encoded), encoding="utf-8")
    write_entry(output / "HTML_ANALYSIS.html", "index.html")
    assets.update(output / name for name in ("index.html", "gallery.html", "HTML_ANALYSIS.html", "analysis.json",
                  "summary.csv", "per_category.csv", "per_image.csv", "paired.csv"))
    heat.pack_assets(output, ARCHIVE, assets)


def build(distance_root, residual_root, output, max_side=512, expected=251):
    distance_root, output = Path(distance_root).resolve(), Path(output).resolve()
    inputs = locked_inputs(distance_root)
    cfg, rows = inputs[:2]
    residual_root = Path(residual_root or cfg["base_work_dir"]).resolve()
    if len(rows) != expected or max_side < 64:
        raise ValueError(f"Expected all {expected} LD test images (found {len(rows)}), MAX_SIDE must be >=64")
    for root in {distance_root, residual_root, Path(cfg["base_work_dir"]).resolve()}:
        if output == root or output in root.parents or root in output.parents:
            raise ValueError("Report output must be separate from sealed experiments")
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    native = native_residual(residual_root, cfg, rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ld-render-", dir=output.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        export_report(stage, distance_root, residual_root, max_side, inputs, native)
        if output.exists():
            raise FileExistsError(f"Report output appeared during rendering: {output}")
        stage.rename(output)
    print(f"HTML: {output/'index.html'}\nZIP: {output/ARCHIVE}", flush=True)
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--distance-work-dir", type=Path, required=True)
    parser.add_argument("--residual-work-dir", type=Path, help="Defaults to the original path recorded in the comparison lock")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-side", type=int, default=512)
    args = parser.parse_args()
    build(args.distance_work_dir, args.residual_work_dir, args.output_dir, args.max_side)
