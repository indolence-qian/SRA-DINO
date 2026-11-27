"""Build an offline, paired soft/nearest comparison from locked results."""
from argparse import Namespace
from collections import Counter
import json
import math
from pathlib import Path

import coreset_t3_hr_experiment as baseline
import coreset_t3_matching_ablation as experiment
import render_four_dataset_heatmaps as heat
from build_coreset_t3_hr_report import render_assets, summarize
from build_four_dataset_dashboard import write_entry
from build_patchcore_hr_report import csv_file
from tools.text_ablation import evaluation_truth

TEMPLATE = Path(__file__).resolve().parent / "asset" / "coreset_t3_matching.html"


def at_fpr(rows, method, target):
    """Target-normal retrospective comparison, with a shared integer FP budget."""
    normal = sorted((r[method]["score"] for r in rows if not r["label"]), reverse=True)
    abnormal = [r[method]["score"] for r in rows if r["label"]]
    if not normal:
        return dict(matched_fp_budget=None, matched_fp=None, matched_fpr=None, matched_recall=None, matched_threshold=None)
    budget = math.floor(target * len(normal))
    threshold = normal[budget]
    fp = sum(score > threshold for score in normal)
    tp = sum(score > threshold for score in abnormal)
    return dict(matched_fp_budget=budget, matched_fp=fp, matched_fpr=fp/len(normal),
                matched_recall=tp/len(abnormal) if abnormal else None, matched_threshold=threshold)


def build_report(root, fraction):
    cfg, soft_cfg, states, archives, lock_sha = experiment.evaluation_inputs(root)
    groups = baseline.groups_for(archives["soft"][0], "eval")
    rows = [row for group in groups.values() for row in group]
    _, samples, sampling = heat.select_samples(rows, Namespace(datasets=",".join(heat.TARGETS), categories="",
        sample_fraction=fraction, limit_per_category=0, seed=soft_cfg["memory_seed"]))
    sampled = {r["id"] for r in samples}
    name = "sample" + format(fraction*100, ".10g").replace(".", "p")
    output = (root / "html" / name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    points = {method: [] for method in experiment.METHODS}
    cases, gallery, assets = [], [], set()
    for key, group in groups.items():
        info = heat.read_json(root / "metrics" / ("__".join(key) + ".json"))
        hashes = experiment.mask_hashes(group)
        if info["identity"] != dict(lock_sha=lock_sha, masks=hashes):
            raise ValueError(f"Changed full-cohort evaluation inputs: {key}")
        metrics = info["results"]
        for method in experiment.METHODS:
            if set(metrics[method]["cases"]) != set(hashes):
                raise ValueError(f"Incomplete case metrics: {key}/{method}")
            points[method].append(dict(method=method, **metrics[method]["point"]))
        for row in group:
            case = {method: metrics[method]["cases"][row["id"]] for method in experiment.METHODS}
            case.update(id=row["id"], dataset=row["dataset"], category=row["category"],
                        filename=Path(row["image_path"]).name, label=bool(row["mask_path"]),
                        annotation_kind=metrics["nearest"]["point"]["annotation_kind"], in_gallery=row["id"] in sampled)
            cases.append(case)
            if case["in_gallery"]:
                truth = evaluation_truth(row, soft_cfg["eval_size"])[0]
                files = {}
                for method, (archive, sealed) in archives.items():
                    values = baseline.score_map(baseline.score_path(archive, "eval", row), sealed["scores"][row["id"]], soft_cfg["eval_size"])
                    # A positive scale floor keeps a degenerate source IQR from producing a binary heatmap.
                    display = dict(states[method], display_scale=max(states[method]["display_scale"], .15*states[method]["pixel"]))
                    rendered = render_assets(output / method, row, values, truth, display)
                    files[method] = {key: f"{method}/{path}" for key, path in rendered.items()
                                     if method == "soft" or key not in ("original", "gt")}
                    assets.update(output / path for path in files[method].values())
                gallery.append(dict(case, files=files))

    summaries = []
    dataset_cases = {dataset: [r for r in cases if r["dataset"] == dataset] for dataset in heat.TARGETS}
    for method, category_points in points.items():
        for row in summarize(category_points):
            matched = at_fpr(dataset_cases[row["dataset"]], method, soft_cfg["image_fpr"])
            summaries.append(dict(method=method, **row, **matched))
    paired = []
    for dataset, group in dataset_cases.items():
        changes = Counter((r["soft"]["outcome"], r["nearest"]["outcome"]) for r in group)
        paired.append(dict(dataset=dataset, recovered_FN=changes["FN", "TP"], new_FN=changes["TP", "FN"],
                           resolved_FP=changes["FP", "TN"], new_FP=changes["TN", "FP"]))
    flat = [dict({k: v for k, v in row.items() if k not in experiment.METHODS}, method=method, **row[method])
            for row in cases for method in experiment.METHODS]
    categories = [row for method in experiment.METHODS for row in points[method]]
    for filename, records in (("summary.csv", summaries), ("per_category.csv", categories), ("per_image.csv", flat), ("paired.csv", paired)):
        csv_file(output / filename, records)
    payload = dict(summary=summaries, categories=categories, paired=paired, cases=gallery, sampling=sampling, thresholds=states,
                   total=len(rows), temperature=soft_cfg["temperature"], image_fpr=soft_cfg["image_fpr"], pixel_fpr=soft_cfg["pixel_fpr"],
                   high_weight=soft_cfg["high_weight"], t3_sha256=soft_cfg["t3"]["snapshot_sha"],
                   soft_lock_sha256=cfg["inputs"]["eval/locked.json"], nearest_lock_sha256=lock_sha)
    heat.write_json(output / "analysis.json", payload)
    heat.write_json(output / "sampling.json", sampling)
    template = TEMPLATE.read_text(encoding="utf-8")
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    for filename, gallery_only in (("index.html", "false"), ("gallery.html", "true")):
        page = template.replace("__GALLERY_ONLY__", gallery_only).replace("__DATA__", encoded)
        (output / filename).write_text(page, encoding="utf-8")
    write_entry(output / "HTML_ANALYSIS.html", "index.html")
    assets.update(output / file for file in ("index.html", "gallery.html", "HTML_ANALYSIS.html", "summary.csv", "per_category.csv",
                  "per_image.csv", "paired.csv", "analysis.json", "sampling.json"))
    archive = heat.pack_assets(output, "coreset_t3_matching_report.zip", assets)
    archive.replace(root / "coreset_t3_matching_report.zip")
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    write_entry(reports / "HTML_ANALYSIS.html", f"../html/{name}/index.html")
    heat.write_json(reports / "summary.json", summaries)
    print(f"Paired full evaluation: {len(rows)} images. Gallery: {len(gallery)} images.", flush=True)
    print(f"HTML: {output / 'index.html'}\nZIP: {root / 'coreset_t3_matching_report.zip'}", flush=True)
    return output
