"""Build a relocatable single-model report from sealed predictions and metrics."""
from argparse import Namespace
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

import coreset_t3_hr_experiment as experiment
import render_four_dataset_heatmaps as heat
from build_four_dataset_dashboard import evaluation_truth, write_entry
from build_patchcore_hr_report import METRICS, csv_file, interval
from tools.residual_text_runtime import unchanged

TEMPLATE = Path(__file__).resolve().parent / "asset" / "coreset_t3_hr_dashboard.html"


def summarize(points):
    summary = []
    for dataset in heat.TARGETS:
        group = [p for p in points if p["dataset"] == dataset]
        counts = {key: sum(p[key] for p in group) for key in ("images", "normal_images", "abnormal_images", "TP", "TN", "FP", "FN", "empty_masks")}
        row = dict(dataset=dataset, categories=len(group), **counts,
                   image_FPR=counts["FP"]/counts["normal_images"] if counts["normal_images"] else None,
                   image_recall=counts["TP"]/counts["abnormal_images"] if counts["abnormal_images"] else None)
        for metric in METRICS:
            valid = [p[metric] for p in group if p[metric] is not None]
            row[metric] = sum(valid)/len(valid) if valid else None
            row[metric+"_valid_categories"] = len(valid)
        bounds = interval(counts["FP"], counts["normal_images"])
        row["image_FPR_95_low"], row["image_FPR_95_high"] = bounds or (None, None)
        summary.append(row)
    return summary


def render_assets(output, row, values, truth, state):
    unchanged(row)
    folder = output / row["dataset"] / row["category"]
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(row["image_path"]) as image:
        size = heat.thumbnail_size(image.size, 512)
        original = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    scaled = np.clip((values-state["pixel"])/state["display_scale"], -60., 60.)
    color = Image.fromarray(heat.jet(1/(1+np.exp(-scaled)))).resize(size, Image.Resampling.BILINEAR)
    gt = Image.fromarray(truth.astype(np.uint8)*255).resize(size, Image.Resampling.NEAREST)
    predicted = values > state["pixel"]
    errors = np.zeros((*truth.shape, 3), np.uint8)
    errors[predicted & truth] = (30, 180, 105)
    errors[predicted & ~truth] = (239, 68, 68)
    errors[~predicted & truth] = (55, 120, 245)
    errors = np.asarray(Image.fromarray(errors).resize(size, Image.Resampling.NEAREST))
    pixels = np.asarray(original).copy()
    active = errors.any(-1)
    pixels[active] = (.35*pixels[active] + .65*errors[active]).astype(np.uint8)
    files = {}
    images = dict(original=original, gt=gt, heatmap=color, overlay=Image.blend(original, color, .45), errors=Image.fromarray(pixels))
    for name, image in images.items():
        suffix = "png" if name in ("gt", "heatmap") else "jpg"
        path = folder / f"{row['id']}_{name}.{suffix}"
        image.save(path)
        files[name] = path.relative_to(output).as_posix()
    return files


def build_report(root, fraction):
    cfg, state, lock, grouped, lock_sha = experiment.evaluation_context(root)
    rows = [r for group in grouped.values() for r in group]
    eligible, samples, sampling = heat.select_samples(rows, Namespace(datasets=",".join(heat.TARGETS),
        categories="", sample_fraction=fraction, limit_per_category=0, seed=cfg["memory_seed"]))
    assert len(eligible) == len(rows)
    chosen = {row["id"] for row in samples}
    name = "sample" + format(fraction*100, ".10g").replace(".", "p")
    output = (root / "html" / name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    points, cases, assets, all_cases = [], [], set(), []
    for key, group in grouped.items():
        metrics = heat.read_json(root / "metrics" / ("__".join(key)+".json"))
        hashes = {r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r in group}
        if metrics["identity"] != dict(lock_sha=lock_sha, masks=hashes) or set(metrics["cases"]) != set(hashes):
            raise ValueError(f"Stale or incomplete evaluation: {key}")
        points.append(metrics["point"])
        for row in group:
            row_id = row["id"]
            case = dict(id=row_id, dataset=row["dataset"], category=row["category"], filename=Path(row["image_path"]).name,
                        label=bool(row["mask_path"]), annotation_kind=metrics["point"]["annotation_kind"],
                        in_gallery=row_id in chosen, **metrics["cases"][row_id])
            all_cases.append(case)
            if row_id in chosen:
                values = experiment.score_map(experiment.score_path(root, "eval", row), lock["scores"][row_id], cfg["eval_size"])
                truth, _ = evaluation_truth(row, cfg["eval_size"])
                files = render_assets(output, row, values, truth, state)
                assets.update(output / path for path in files.values())
                cases.append(dict(case, files=files))
    summary = summarize(points)
    csv_file(output / "summary.csv", summary)
    csv_file(output / "per_category.csv", points)
    csv_file(output / "per_image.csv", all_cases)
    payload = dict(summary=summary, categories=points, cases=cases, sampling=sampling, thresholds=state,
                   total=len(rows), prediction_lock_sha256=lock_sha,
                   config=dict(temperature=cfg["temperature"], normal_count=cfg["normal_count"], high_weight=cfg["high_weight"],
                               text_epoch=cfg["t3"]["epoch"], text_sha256=cfg["t3"]["snapshot_sha"],
                               image_fpr=cfg["image_fpr"], pixel_fpr=cfg["pixel_fpr"]))
    heat.write_json(output / "analysis.json", payload)
    heat.write_json(output / "sampling.json", sampling)
    template = TEMPLATE.read_text(encoding="utf-8")
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    for filename, gallery_mode in (("index.html", "false"), ("gallery.html", "true")):
        (output / filename).write_text(template.replace("__GALLERY__", gallery_mode).replace("__DATA__", encoded), encoding="utf-8")
    write_entry(output / "HTML_ANALYSIS.html", "index.html")
    (output / "README.txt").write_text(
        "Extract the complete ZIP and open index.html. All assets use relative paths.\n"
        "Tables and per_image.csv cover the entire test cohort. The image gallery is stratified by dataset/category/image label.\n"
        "Independent source-normal image/pixel thresholds are used with a strict greater-than test.\n"
        "LD localization uses box-derived GT. Abnormal empty masks retain their image labels.\n", encoding="utf-8")
    assets.update(output / name for name in ("index.html", "gallery.html", "HTML_ANALYSIS.html", "summary.csv", "per_category.csv",
                                             "per_image.csv", "analysis.json", "sampling.json", "README.txt"))
    archive = heat.pack_assets(output, "coreset_t3_hr_report.zip", assets)
    archive.replace(root / "coreset_t3_hr_report.zip")
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    write_entry(reports / "HTML_ANALYSIS.html", f"../html/{name}/index.html")
    heat.write_json(reports / "summary.json", summary)
    references = Counter(p["normal_references"] for p in points)
    print(f"Full evaluation: {len(rows)} images. Gallery: {len(cases)} images. Normal references per category: {dict(references)}", flush=True)
    print(f"HTML: {output/'index.html'}\nZIP: {root/'coreset_t3_hr_report.zip'}", flush=True)
    return output
