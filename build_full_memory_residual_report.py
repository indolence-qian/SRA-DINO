"""Package full-cohort results and an offline, stratified paired gallery."""

from argparse import Namespace
from html import escape
import json
from pathlib import Path

import build_coreset_t3_hr_report as reports
from build_four_dataset_dashboard import write_entry
from build_patchcore_hr_report import csv_file
import full_memory_residual_experiment as experiment
import render_four_dataset_heatmaps as heat
from tools.text_ablation import evaluation_truth


def build_report(root, fraction, *, report_title=None, archive_name="full_memory_residual_report.zip",
                 fresh_four_title="新选 4 张参考 · 最近邻距离 · 五视图", report_experiment=None):
    cfg, decision, lock, groups, lock_sha = experiment.evaluation_context(root)
    rows = [row for group in groups.values() for row in group]
    _, sample, sampling = heat.select_samples(rows, Namespace(datasets=",".join(heat.TARGETS), categories="",
        sample_fraction=fraction, limit_per_category=0, seed=cfg["seed"]))
    sampled = {r["id"] for r in sample}
    sample_name = "sample" + format(100*fraction, ".10g").replace(".", "p")
    output = root / "reports" / sample_name
    output.mkdir(parents=True, exist_ok=True)
    state = decision["thresholds"]
    cases, flat, categories, assets = [], [], [], set()
    for key, group in groups.items():
        metrics = heat.read_json(root / "metrics" / ("__".join(key) + ".json"))
        masks = {r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r in group}
        if metrics["identity"] != dict(lock=lock_sha, masks=masks):
            raise ValueError(f"Stale evaluation: {key}")
        categories.extend(metrics["categories"].values())
        for row in group:
            rid = row["id"]
            case = dict(id=rid, dataset=key[0], category=key[1], filename=Path(row["image_path"]).name,
                        label=bool(row["mask_path"]), annotation_kind="bounding_box" if key[0] == "ld" else "as_provided_mask",
                        in_gallery=rid in sampled)
            by_method = {name: metrics["cases"][name][rid] for name in experiment.METHODS}
            flat.extend(dict(**case, method=name, **point) for name, point in by_method.items())
            if rid not in sampled:
                continue
            truth = evaluation_truth(row, cfg["eval_size"])[0]
            path = experiment.artifact_path(root, row, "predictions")
            maps = experiment.artifact_read(path, lock["files"][rid])
            files = {}
            for name in experiment.METHODS:
                rendered = reports.render_assets(output / name, row, maps[name], truth, state[name])
                kept = rendered if name == "four_hr" else {k: v for k, v in rendered.items() if k not in ("original", "gt")}
                files[name] = {k: f"{name}/{v}" for k, v in kept.items()}
                assets.update(output / v for v in files[name].values())
            cases.append(dict(**case, metrics=by_method, files=files))
    summary = []
    for name in experiment.METHODS:
        points = [v for v in categories if v["method"] == name]
        for point in reports.summarize(points):
            dataset = [r for r in points if r["dataset"] == point["dataset"]]
            small = {key: sum(r[key] for r in dataset) for key in ("small_components", "small_hits_source_threshold")}
            summary.append(dict(method=name, **point, **small))
    for name, records in (("summary", summary), ("per_category", categories), ("per_image", flat)):
        csv_file(output / (name + ".csv"), records)
    data = dict(methods=experiment.METHODS, summary=summary, categories=categories, cases=cases,
                sampling=sampling, images=len(rows), thresholds=state, source_val=decision["source_val"],
                epoch=decision["epoch"], text_strength=decision["text_strength"],
                source_recommended_strength=decision["source_recommended_strength"], high_weight=cfg["high_weight"],
                image_fpr=cfg["image_fpr"], pixel_fpr=cfg["pixel_fpr"], prediction_lock_sha256=lock_sha,
                historical_four=cfg["cohort"] is not None)
    if not data["historical_four"]:
        data["methods"] = dict(experiment.METHODS, four_hr=fresh_four_title)
    if report_experiment is not None:
        data["experiment"] = report_experiment
    heat.write_json(output / "analysis.json", data)
    heat.write_json(output / "sampling.json", sampling)
    template = (experiment.REPO / "asset/full_memory_residual.html").read_text(encoding="utf-8")
    if report_title is not None:
        template = template.replace("全量正常库残差检测", escape(report_title))
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    for filename, gallery_only in (("index.html", "false"), ("gallery.html", "true")):
        page = template.replace("__GALLERY_ONLY__", gallery_only).replace("__DATA__", encoded)
        (output / filename).write_text(page, encoding="utf-8")
    write_entry(output / "HTML_ANALYSIS.html", "index.html")
    assets.update(output / name for name in ("index.html", "gallery.html", "HTML_ANALYSIS.html", "summary.csv",
                                             "per_category.csv", "per_image.csv", "analysis.json", "sampling.json"))
    archive = heat.pack_assets(output, archive_name, assets)
    write_entry(root / "reports" / "HTML_ANALYSIS.html", f"{sample_name}/index.html")
    print(f"Full metrics: {len(rows)} images. Sampled gallery: {len(cases)} images.\nHTML: {output/'index.html'}\nZIP: {archive}", flush=True)
    return output
