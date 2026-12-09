#!/usr/bin/env python3
"""Export all LD cases from the paper baseline's locked Coreset32 predictions."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from html import escape
from itertools import combinations
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import build_coreset_t3_hr_report as summaries
import render_four_dataset_heatmaps as heat
from build_four_dataset_dashboard import write_entry
from build_ld_distance_vs_residual import render as render_case
from build_patchcore_hr_report import csv_file
from coreset32_residual_experiment import METHODS, PROTOCOL
from tools.patchcore_hr import image_diagnosis
from tools.text_ablation import evaluation_truth


PAPER_LOCK = "41cb0d8ad5355d54b4a776042d6a6b73213707a34d1cb3228dbd94c024b00b37"
ARCHIVE = "coreset32_ld_full_report.zip"
TEMPLATE = Path(__file__).resolve().parent / "asset" / "full_memory_residual.html"
TITLE = "最终基线 · LD 全量对照 · Coreset32 + fresh T3"


def required(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing original artifact: {path}. Restore the sealed run; report mode never trains or infers.")
    return path


def locked_inputs(root, expected_sha):
    cfg = heat.read_json(required(root / "config.json"))
    if cfg.get("protocol") != PROTOCOL:
        raise ValueError("BASELINE_DIR must be the sealed Coreset32 fresh-T3 run")
    lock_path = required(root / "predictions_lock.json")
    lock_sha = heat.sha256(lock_path)
    if lock_sha != expected_sha:
        raise ValueError(f"Prediction lock differs from the paper baseline: {lock_sha}")
    lock = heat.read_json(lock_path)
    manifest = required(root / "manifest.json")
    if heat.sha256(manifest) != cfg["manifest_sha"]:
        raise ValueError("The original test manifest has changed")
    rows = [r for r in heat.read_json(manifest) if r["partition"] == "eval"]
    ids = {heat.component(r["id"]) for r in rows}
    decision_path = required(root / "decision.json")
    decision = heat.read_json(decision_path)
    cfg_hash = heat.fingerprint(cfg)
    if (len(rows) != len(ids) or set(lock["files"]) != ids or decision["config"] != cfg_hash
            or lock["identity"] != dict(config=cfg_hash, decision=heat.sha256(decision_path))):
        raise ValueError("Test manifest, thresholds and prediction lock do not belong to the same run")
    state = decision["thresholds"]
    if set(state) != set(METHODS) or any(s["display_scale"] <= 0 or not all(
            math.isfinite(s[k]) for k in ("image", "pixel", "display_scale")) for s in state.values()):
        raise ValueError("Missing or invalid original source thresholds")
    return cfg, decision, lock, lock_sha, rows


def locked_maps(root, rid, lock, size):
    path = required(root / "predictions" / (rid + ".npz"))
    if heat.sha256(path) != lock["files"][rid]:
        raise ValueError(f"Locked prediction has changed: {path}")
    with np.load(path, allow_pickle=False) as matrices:
        maps = {method: matrices[method] for method in METHODS}
    if any(v.shape != (size, size) or v.dtype != np.float32 or not np.isfinite(v).all() for v in maps.values()):
        raise ValueError(f"Invalid LD heatmaps: {path}")
    return maps


def paired_transitions(cases):
    rows = []
    for left, right in combinations(METHODS, 2):
        counts = Counter((c["metrics"][left]["outcome"], c["metrics"][right]["outcome"]) for c in cases)
        rows.append(dict(left=left, right=right, images=len(cases), recovered_FN=counts["FN", "TP"],
            new_FN=counts["TP", "FN"], resolved_FP=counts["FP", "TN"], new_FP=counts["TN", "FP"]))
    return rows


def export_report(root, stage, inputs, ld_rows, max_side):
    cfg, decision, lock, lock_sha, _ = inputs
    state, size = decision["thresholds"], cfg["eval_size"]
    settings = Namespace(datasets="ld", categories="", sample_fraction=1., limit_per_category=0, seed=cfg["seed"])
    _, ordered, sampling = heat.select_samples(ld_rows, settings)
    groups = defaultdict(list)
    for row in ordered:
        groups[heat.component(row["category"])].append(row)
    points, cases, flat, assets = [], [], [], set()
    for category, rows in groups.items():
        metrics = heat.read_json(required(root / "metrics" / f"ld__{category}.json"))
        ids = {r["id"] for r in rows}
        masks = {r["id"]: heat.sha256(required(Path(r["mask_path"]))) if r["mask_path"] else None for r in rows}
        if (metrics["identity"] != dict(lock=lock_sha, masks=masks)
                or set(metrics["categories"]) != set(METHODS) or set(metrics["cases"]) != set(METHODS)
                or any(set(metrics["cases"][m]) != ids for m in METHODS)):
            raise ValueError(f"Incomplete or stale locked LD evaluation: {category}")
        counts = {method: Counter() for method in METHODS}
        for row in rows:
            rid, label = row["id"], bool(row["mask_path"])
            maps = locked_maps(root, rid, lock, size)
            truth, _ = evaluation_truth(row, size)
            by_method = {m: image_diagnosis(maps[m], truth, label, state[m]["image"], state[m]["pixel"]) for m in METHODS}
            if any(by_method[m] != metrics["cases"][m][rid] for m in METHODS):
                raise ValueError(f"Locked per-image metrics do not match scores or GT: {rid}")
            rendered = render_case(stage, row, truth, maps, state, max_side)
            shared = {k: rendered[k] for k in ("original", "gt")}
            files = {m: dict(rendered[m], **shared) if m == "four_hr" else rendered[m] for m in METHODS}
            assets.update(stage / name for method in files.values() for name in method.values())
            case = dict(id=rid, dataset="ld", category=category, filename=Path(row["image_path"]).name,
                        label=label, annotation_kind="bounding_box", in_gallery=True)
            cases.append(dict(**case, metrics=by_method, files=files))
            for method, point in by_method.items():
                counts[method][point["outcome"]] += 1
                flat.append(dict(**case, method=method, **point))
        for method in METHODS:
            point = metrics["categories"][method]
            if (point["dataset"], point["category"], point["method"], point["images"], point["annotation_kind"]) != (
                    "ld", category, method, len(rows), "bounding_box") or any(
                    point[k] != counts[method][k] for k in ("TP", "TN", "FP", "FN")):
                raise ValueError(f"LD category totals do not match the locked cohort: {category}/{method}")
            points.append(point)
        print(f"LD {category}: {len(rows)} images rendered, total {len(cases)}/{len(ld_rows)}", flush=True)

    summary = []
    for method in METHODS:
        group = [p for p in points if p["method"] == method]
        point = next(p for p in summaries.summarize(group) if p["dataset"] == "ld")
        small = {k: sum(p[k] for p in group) for k in ("small_components", "small_hits_source_threshold")}
        summary.append(dict(method=method, **point, **small))
    paired = paired_transitions(cases)
    labels = METHODS if cfg["cohort"] is not None else dict(METHODS, four_hr="新选 4 张 · 同预算 Coreset · 距离")
    data = dict(methods=labels, summary=summary, categories=points, cases=cases, sampling=sampling,
                images=len(ld_rows), thresholds=state, image_fpr=cfg["image_fpr"], pixel_fpr=cfg["pixel_fpr"],
                epoch=decision["epoch"], text_strength=decision["text_strength"],
                source_recommended_strength=decision["source_recommended_strength"], paired=paired,
                prediction_lock_sha256=lock_sha, render_max_side=max_side, eval_size=size)
    for name, records in (("summary", summary), ("per_category", points), ("per_image", flat), ("paired_transitions", paired)):
        csv_file(stage / (name + ".csv"), records)
    heat.write_json(stage / "analysis.json", data)
    heat.write_json(stage / "sampling.json", sampling)
    template = TEMPLATE.read_text(encoding="utf-8").replace("全量正常库残差检测", escape(TITLE)).replace(
        "按数据集、类别、图像标签和文件名分层抽样 ${pct(data.sampling.fraction)}。", "图库覆盖全部 LD 测试图，不抽样。"
    ).replace("没有匹配的抽样样本", "没有匹配的样本").replace(
        '<a href="per_image.csv">全量逐图 CSV</a>', '<a href="per_image.csv">全量逐图 CSV</a><a href="paired_transitions.csv">误报／漏报变化 CSV</a>')
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    for filename, gallery_only in (("index.html", "false"), ("gallery.html", "true")):
        (stage / filename).write_text(template.replace("__GALLERY_ONLY__", gallery_only).replace("__DATA__", encoded), encoding="utf-8")
    write_entry(stage / "HTML_ANALYSIS.html", "index.html")
    assets.update(stage / name for name in ("index.html", "gallery.html", "HTML_ANALYSIS.html", "analysis.json",
                  "sampling.json", "summary.csv", "per_category.csv", "per_image.csv", "paired_transitions.csv"))
    heat.pack_assets(stage, ARCHIVE, assets)


def build(root, output, max_side=512, *, expected_sha=PAPER_LOCK, expected_images=251):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or output in root.parents or root in output.parents:
        raise ValueError("OUTPUT_DIR must be separate from the original BASELINE_DIR")
    if output.exists():
        raise FileExistsError(f"Report already exists; choose a new OUTPUT_DIR: {output}")
    if max_side < 64:
        raise ValueError("MAX_SIDE must be at least 64")
    inputs = locked_inputs(root, expected_sha)
    ld_rows = [r for r in inputs[-1] if r["dataset"] == "ld"]
    if len(ld_rows) != expected_images:
        raise ValueError(f"Expected {expected_images} LD test images, found {len(ld_rows)}")
    for row in ld_rows:
        required(root / "predictions" / (row["id"] + ".npz"))
        required(Path(row["image_path"]))
        if row["mask_path"]:
            required(Path(row["mask_path"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".coreset32-ld-report-", dir=output.parent) as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        export_report(root, stage, inputs, ld_rows, max_side)
        if output.exists():
            raise FileExistsError(f"Another export already created {output}")
        stage.rename(output)
    print(f"Full LD metrics and gallery: {len(ld_rows)}/{len(ld_rows)} images × {len(METHODS)} methods\n"
          f"HTML: {output/'index.html'}\nZIP: {output/ARCHIVE}", flush=True)
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-side", type=int, default=512)
    args = parser.parse_args()
    build(args.baseline_dir, args.output_dir, args.max_side)
