#!/usr/bin/env python3
"""Portable offline comparison report from locked HR-memory predictions."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

import patchcore_hr_experiment as experiment
import render_four_dataset_heatmaps as heat
from build_four_dataset_dashboard import evaluation_truth, write_entry
from tools.patchcore_hr import METHODS

TEMPLATE = Path(__file__).resolve().parent / "asset" / "patchcore_hr_dashboard.html"
METRICS = ("I_AUROC", "I_AP", "P_AUROC", "P_AP", "PRO_exact", "F1_best", "mean_dice",
           "background_FPR_source_threshold", "pixel_recall_source_threshold")


def csv_file(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty comparison table")
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def interval(success, total):
    if not total:
        return None
    z = 1.96
    p = success/total
    center = (p+z*z/(2*total))/(1+z*z/total)
    radius = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/(1+z*z/total)
    return [max(0., center-radius), min(1., center+radius)]


def summarize(points):
    rows = []
    for dataset in heat.TARGETS:
        for method in METHODS:
            selected = [p for p in points if p["dataset"] == dataset and p["method"] == method["id"]]
            if not selected:
                continue
            row = dict(dataset=dataset, method=method["id"], images=sum(p["images"] for p in selected), categories=len(selected))
            for key in ("TP", "TN", "FP", "FN", "normal_images", "abnormal_images", "empty_masks", "legacy_pixel_threshold_FP"):
                row[key] = sum(p[key] for p in selected)
            row.update(image_FPR=row["FP"]/row["normal_images"] if row["normal_images"] else None,
                       image_recall=row["TP"]/row["abnormal_images"] if row["abnormal_images"] else None,
                       image_FPR_interval=interval(row["FP"], row["normal_images"]))
            for metric in METRICS:
                valid = [p[metric] for p in selected if p[metric] is not None]
                row[metric] = float(np.mean(valid)) if valid else None
                row[metric+"_valid_categories"] = len(valid)
            rows.append(row)
    return rows


def render_case(output, row, maps, truth, thresholds, max_side):
    folder = Path(output) / heat.component(row["dataset"]) / heat.component(row["category"])
    folder.mkdir(parents=True, exist_ok=True)
    if heat.sha256(row["image_path"]) != row["image_sha"]:
        raise ValueError("Original query changed")
    with Image.open(row["image_path"]) as image:
        size = heat.thumbnail_size(image.size, max_side)
        original = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    files = {}
    def save(image, suffix):
        path = folder / (row["id"]+"_"+suffix)
        image.save(path)
        return path.relative_to(output).as_posix()
    files["original"] = save(original, "original.jpg")
    files["gt"] = save(Image.fromarray(truth.astype(np.uint8)*255).resize(size, Image.Resampling.NEAREST), "gt.png")
    files["methods"] = {}
    for method in METHODS:
        name = method["id"]
        values = maps[name]
        state = thresholds[name]
        shown = 1/(1+np.exp(-np.clip((values-state["pixel"])/state["display_scale"], -60, 60)))
        shown = np.asarray(Image.fromarray(shown).resize(size, Image.Resampling.BILINEAR))
        heatmap = Image.fromarray(heat.jet(shown))
        predicted = values > state["pixel"]
        colors = np.zeros((*truth.shape, 3), np.uint8)
        colors[predicted & truth] = [30, 180, 105]
        colors[predicted & ~truth] = [239, 68, 68]
        colors[~predicted & truth] = [55, 120, 245]
        colors = np.asarray(Image.fromarray(colors).resize(size, Image.Resampling.NEAREST))
        pixels = np.asarray(original).copy()
        active = colors.any(-1)
        pixels[active] = (.35*pixels[active]+.65*colors[active]).astype(np.uint8)
        files["methods"][name] = dict(
            heatmap=save(heatmap, name+"_heatmap.png"),
            overlay=save(Image.blend(original, heatmap, .45), name+"_overlay.jpg"),
            errors=save(Image.fromarray(pixels), name+"_errors.jpg"))
    prediction = Image.fromarray((maps["memN_coreset"] > thresholds["memN_coreset"]["pixel"]).astype(np.uint8)*255).resize(size, Image.Resampling.NEAREST)
    files["prediction"] = save(prediction, "memN_prediction.png")
    panels = [("Original", files["original"]), ("GT (box proxy for LD)", files["gt"]),
              ("v1 full HR overlay", files["methods"]["v1_full"]["overlay"]),
              ("Expanded coreset HR overlay", files["methods"]["memN_coreset"]["overlay"]),
              ("v1 full pixel errors", files["methods"]["v1_full"]["errors"]),
              ("Expanded coreset pixel errors", files["methods"]["memN_coreset"]["errors"])]
    width = max(260, size[0])
    canvas = Image.new("RGB", (3*width, 2*(size[1]+32)), "#eef3f8")
    draw = ImageDraw.Draw(canvas)
    for index, (title, path) in enumerate(panels):
        x, y = (index % 3)*width, (index//3)*(size[1]+32)
        draw.text((x+5, y+5), title, fill="black", font=heat.font(14))
        with Image.open(output / path) as image:
            canvas.paste(image.convert("RGB"), (x+(width-size[0])//2, y+32))
    files["panel"] = save(canvas, "comparison_panel.jpg")
    return files


def flatten_assets(files):
    for key, value in files.items():
        if key == "methods":
            for item in value.values():
                yield from item.values()
        else:
            yield value


def build_report(args):
    root = Path(args.work_dir)
    cfg = experiment.config(root)
    rows, lock = experiment.verify_predictions(root, cfg)
    thresholds = heat.read_json(root / "thresholds.json")
    if args.max_side < 64:
        raise ValueError("max-side must be >=64")
    sample_args = SimpleNamespace(datasets=",".join(heat.TARGETS), categories="", sample_fraction=args.sample_fraction,
                                  limit_per_category=0, seed=cfg["memory_seed"])
    _, selected, sampling = heat.select_samples(rows, sample_args)
    selected_ids = {r["id"] for r in selected}
    name = format(args.sample_fraction*100, ".10g").replace(".", "p")
    output = (root / "html" / ("sample"+name)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    points, case_metrics, bank_summary = [], {}, []
    for key, queries in experiment.grouped(rows).items():
        path = root / "metrics" / ("__".join(key)+".json")
        info = heat.read_json(path)
        expected = dict(fingerprint=heat.fingerprint(cfg), prediction_lock_sha=heat.sha256(root / "predictions" / "locked.json"),
                        mask_hashes={r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r in queries})
        if info["identity"] != expected:
            raise ValueError("Full-cohort evaluation changed or no longer matches masks/prediction lock")
        points.extend(info["metrics"])
        case_metrics.update(info["cases"])
        bank = heat.read_json(root / "banks" / ("__".join(key)) / "banks.json")
        bank_summary.append(dict(dataset=key[0], category=key[1], methods=bank["methods"], references=bank["references"]))
    cases, gallery = [], []
    for index, row in enumerate(rows, 1):
        if row["id"] not in selected_ids:
            continue
        truth, mask_sha = evaluation_truth(row, cfg["eval_size"])
        maps = experiment.read_prediction(root / "predictions" / (row["id"]+".npz"), cfg,
            expected_sha=lock["files"][f"predictions/{row['id']}.npz"])
        files = render_case(output, row, maps, truth, thresholds, args.max_side)
        cases.append(dict(id=row["id"], dataset=row["dataset"], category=row["category"],
            filename=Path(row["image_path"]).name, label=int(bool(row["mask_path"])),
            annotation_kind="bounding_box" if row["dataset"] == "ld" else "as_provided_mask",
            metrics=case_metrics[row["id"]], files=files, mask_sha256=mask_sha))
        gallery.append(dict(row, files=dict(panel=files["panel"], full_heatmap=files["methods"]["memN_coreset"]["heatmap"],
            visual_heatmap=files["methods"]["v1_full"]["heatmap"], overlay=files["methods"]["memN_coreset"]["overlay"], prediction=files["prediction"])))
        print(f"HTML assets {len(cases)}/{len(selected)}: {row['dataset']}/{row['category']}", flush=True)
    summary = summarize(points)
    data = dict(version=1, config=cfg, methods=list(METHODS), datasets=summary, categories=points, cases=cases,
        report_provenance=dict(builder_sha256=heat.sha256(__file__), template_sha256=heat.sha256(TEMPLATE)),
        sampling=sampling, thresholds=thresholds, banks=bank_summary, coverage=dict(full=len(rows), visualized=len(cases)),
        prediction_lock_sha256=heat.sha256(root / "predictions" / "locked.json"))
    heat.write_json(output / "analysis.json", data)
    heat.write_json(output / "sampling.json", sampling)
    heat.write_json(output / "normal_memory_summary.json", bank_summary)
    heat.make_gallery(output, gallery)
    (output / "index.html").replace(output / "gallery.html")
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count("__PATCHCORE_HR_DATA__") != 1:
        raise ValueError("Invalid comparison HTML template")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    (output / "index.html").write_text(template.replace("__PATCHCORE_HR_DATA__", payload), encoding="utf-8")
    write_entry(output / "HTML_ANALYSIS.html", "index.html")
    csv_file(output / "summary.csv", [{k: v for k, v in row.items() if k != "image_FPR_interval"} for row in summary])
    csv_file(output / "per_category.csv", points)
    flat = []
    for row in rows:
        for method, point in case_metrics[row["id"]].items():
            flat.append(dict(id=row["id"], dataset=row["dataset"], category=row["category"],
                filename=Path(row["image_path"]).name, label=int(bool(row["mask_path"])),
                in_gallery=row["id"] in selected_ids, method=method, **point))
    csv_file(output / "per_image.csv", flat)
    (output / "README.txt").write_text(
        "Extract the ENTIRE archive, then open index.html or HTML_ANALYSIS.html. All resources are relative and local.\n"
        "Upload the ENTIRE extracted directory to publish on a static host.\n"
        "All six arms retain the original five-view HR geometry. DINO memory is PatchCore-inspired, not an original PatchCore reproduction.\n"
        "Summary/category/per_image CSVs use ALL target images. The gallery uses the uniform 10% sample (or requested fraction).\n"
        "Image FP/FN use separately calibrated source-normal image thresholds. Pixel errors use pixel thresholds.\n"
        "Source-calibrated FPR targets are not guaranteed target FPR. LD GT is box-derived; anomalous empty masks retain image labels.\n"
        "Colors show scores relative to each method's source pixel threshold/IQR, not anomaly probabilities.\n", encoding="utf-8")
    files = {output / n for n in ("index.html", "HTML_ANALYSIS.html", "gallery.html", "README.txt", "analysis.json",
                                 "sampling.json", "normal_memory_summary.json", "summary.csv", "per_category.csv", "per_image.csv")}
    for row in cases:
        files.update(output / name for name in flatten_assets(row["files"]))
    archive = heat.pack_assets(output, "patchcore_hr_comparison_html.zip", files)
    archive.replace(root / "patchcore_hr_comparison_html.zip")
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    write_entry(reports / "HTML_ANALYSIS.html", f"../html/sample{name}/index.html")
    heat.write_json(reports / "summary.json", summary)
    heat.write_json(reports / "html_analysis.json", dict(index=str(output / "index.html"),
        archive=str((root / "patchcore_hr_comparison_html.zip").resolve()), coverage=data["coverage"], sampling=sampling))
    print(f"Interactive HTML: {output / 'index.html'}\nDownload complete ZIP: {root / 'patchcore_hr_comparison_html.zip'}", flush=True)
    return output, data
