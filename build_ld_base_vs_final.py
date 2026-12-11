#!/usr/bin/env python3
"""Compare the historical CLIP+DINO Base with the frozen Coreset32 LD report."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import build_coreset32_ld_report as final
from build_ld_dino_layers import render_layers
import ld_base_comparison as legacy
import render_four_dataset_heatmaps as heat
from build_four_dataset_dashboard import write_entry
from build_patchcore_hr_report import csv_file
from tools.patchcore_hr import image_diagnosis
from tools.text_ablation import corrected_metrics, evaluation_truth


HISTORICAL = Path("base_visa_hfa3_20260908_225850/ckpt/14.pth")
CACHE_PROTOCOL = "ld_base_on_frozen_coreset32_cohort_v1"
METHODS = {"base": "历史基线（CLIP+DINO 双塔）",
           "four_hr": "4 张正常参考图像＋高分辨率局部图像",
           "full_hr": "最多 32 张正常参考图像＋高分辨率局部图像",
           "dual_hr": "最终基线（重训视觉-文本对齐块）",
           "dual_global": "最终基线（无高分辨率局部图像）"}
REPO = Path(__file__).resolve().parent
TEMPLATE = REPO / "asset" / "ld_base_vs_final.html"
ARCHIVE = "ld_base_vs_final_dino_layers.zip"


def cohort(inputs, manifest):
    cfg, decision, _, _, targets = inputs
    targets = [row for row in targets if row["dataset"] == "ld"]
    source_ids = set(cfg["calibration_ids"])
    source = [row for row in manifest if row["id"] in source_ids]
    if (len(targets) != 251 or len(source) != len(source_ids) or not source
            or len(source) != decision["thresholds"]["dual_hr"]["normal_images"]
            or any(row["dataset"] != "visa" or row["mask_path"] or row["partition"] == "eval" for row in source)):
        raise ValueError("Expected the original 251 LD test images and the frozen VisA normal CAL set")
    return source, targets


def row_identity(rows):
    result = {row["id"]: (row["dataset"], row["category"], row["image_sha"],
                          tuple(row["native_size"]), bool(row["mask_path"])) for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate image IDs in prediction cohort")
    return result


def assert_base_cohort(cfg, source, targets, final_cfg, checkpoint=None):
    if (cfg.get("protocol") not in (CACHE_PROTOCOL, legacy.PROTOCOL) or cfg["mode"] != "base"
            or cfg["settings"]["image_size"] != final_cfg["eval_size"]
            or (cfg["image_fpr"], cfg["pixel_fpr"]) != (final_cfg["image_fpr"], final_cfg["pixel_fpr"])
            or row_identity(cfg["source"]) != row_identity(source)
            or row_identity(cfg["targets"]) != row_identity(targets)):
        raise ValueError("Base cache does not match the frozen LD TEST / VisA CAL cohort or threshold protocol")
    saved_checkpoint = Path(cfg["weight_path"])
    if checkpoint is not None:
        if heat.sha256(checkpoint) != cfg["weight_sha256"]:
            raise ValueError("Base cache does not match the requested checkpoint")
    elif saved_checkpoint.parts[-3:] != HISTORICAL.parts:
        raise ValueError("Base cache must identify the archived CLIP+DINO checkpoint; provide BASE_CKPT to verify a relocated file")


def base_predictions(args, final_cfg, source, targets):
    import torch
    from evaluate_ld import checkpoint_mode

    work = args.work_dir
    candidates = (args.base_cache_dir,) if args.base_cache_explicit else (work, args.base_cache_dir)
    for cache in dict.fromkeys(candidates):
        if not (cache / "predictions_lock.json").is_file():
            continue
        cfg = heat.read_json(cache / "config.json")
        try:
            assert_base_cohort(cfg, source, targets, final_cfg, args.base_ckpt)
        except ValueError as error:
            if cache == work or args.base_cache_explicit:
                raise
            print(f"Historical cache does not match this report: {error}", flush=True)
            continue
        legacy.verify(cache, cfg)
        print(f"Reusing sealed Base predictions: {cache}", flush=True)
        return cache, cfg

    if args.base_cache_explicit and args.base_cache_dir != work:
        raise FileNotFoundError("BASE_CACHE_DIR has no sealed predictions_lock.json")
    if args.mode == "report":
        raise FileNotFoundError("No compatible sealed Base cache. Use run mode to recover predictions from the original checkpoint.")

    checkpoint = args.base_ckpt or args.project_root / "checkpoint" / HISTORICAL
    for path in (checkpoint, args.dino_repo_dir / "hubconf.py", args.dino_weights, args.clip_weights):
        final.required(path)
    settings = dict(image_size=final_cfg["eval_size"], hfa_setting="hfa3", dino_model_name="dinov3_vitl16",
                    seed=final_cfg["seed"], dino_repo_dir=str(args.dino_repo_dir),
                    dino_weights=str(args.dino_weights), clip_weights=str(args.clip_weights))
    cfg = dict(protocol=CACHE_PROTOCOL, mode="base", weight_path=str(checkpoint),
               weight_sha256=heat.sha256(checkpoint), dino_sha=heat.sha256(args.dino_weights),
               clip_sha=heat.sha256(args.clip_weights), settings=settings, source=source, targets=targets,
               image_fpr=final_cfg["image_fpr"], pixel_fpr=final_cfg["pixel_fpr"],
               code={name: heat.sha256(REPO / name) for name in legacy.CODE},
               backbone_code=heat.fingerprint({p.relative_to(args.dino_repo_dir).as_posix(): heat.sha256(p)
                   for p in sorted(args.dino_repo_dir.rglob("*.py"))}))
    if (work.exists() and not (work / "config.json").is_file()
            and any(path.name != "dino_layers" for path in work.iterdir())):
        raise ValueError("Use a new or already initialized Base WORK_DIR")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if checkpoint_mode(payload) != "base":
        raise ValueError("BASE_CKPT must be the historical CLIP+DINO Base checkpoint")
    work.mkdir(parents=True, exist_ok=True)
    legacy.immutable(work / "config.json", cfg)
    print(f"Recovering Base predictions from {checkpoint}\nSHA256: {cfg['weight_sha256']}", flush=True)
    legacy.infer(work, cfg, payload, args)
    legacy.verify(work, cfg)
    return work, cfg


def base_category(category, rows, cases, masks, maps, state):
    labels = np.asarray([bool(row["mask_path"]) for row in rows])
    point = corrected_metrics(np.stack(masks), np.stack(maps), labels, state["pixel"])
    if not any(mask.any() for mask in masks):
        point["F1_best"] = None
    counts = Counter(case["outcome"] for case in cases)
    dice = [case["dice"] for case in cases if case["dice"] is not None]
    normal, abnormal = int((~labels).sum()), int(labels.sum())
    return dict(point, dataset="ld", category=category, method="base", images=len(rows),
                normal_images=normal, abnormal_images=abnormal, normal_references=0, annotation_kind="bounding_box",
                image_FPR=counts["FP"] / normal if normal else None,
                image_recall=counts["TP"] / abnormal if abnormal else None,
                mean_dice=float(np.mean(dice)) if dice else None,
                empty_masks=sum(case["empty_anomaly_mask"] for case in cases),
                **{key: counts[key] for key in ("TP", "TN", "FP", "FN")})


def export(stage, final_root, inputs, targets, cache, base_cfg, args):
    cfg, decision, lock, lock_sha, _ = inputs
    size = cfg["eval_size"]
    base_state = legacy.calibrate(cache, base_cfg)
    base_state["display_scale"] = max(base_state["display_scale"], .15 * base_state["pixel"])
    states = {"base": base_state, **decision["thresholds"]}
    _, selected, sampling = heat.select_samples(targets, Namespace(datasets="ld", categories="",
        sample_fraction=args.sample_fraction, limit_per_category=0, seed=cfg["seed"]))
    selected_ids = {row["id"] for row in selected}
    cached_rows = {row["id"]: row for row in base_cfg["targets"]}
    groups = defaultdict(list)
    for row in targets:
        groups[row["category"]].append(row)
    points, cases, flat, assets = [], [], [], set()
    for name, rows in sorted(groups.items()):
        category = heat.component(name)
        rows.sort(key=lambda row: (Path(row["image_path"]).name, row["id"]))
        ids = {row["id"] for row in rows}
        saved = heat.read_json(final.required(final_root / "metrics" / f"ld__{category}.json"))
        hashes = {row["id"]: heat.sha256(final.required(Path(row["mask_path"]))) if row["mask_path"] else None
                  for row in rows}
        if (saved["identity"] != dict(lock=lock_sha, masks=hashes)
                or set(saved["categories"]) != set(final.METHODS) or set(saved["cases"]) != set(final.METHODS)
                or any(set(saved["cases"][name]) != ids for name in final.METHODS)):
            raise ValueError(f"Frozen LD metrics do not match category {category}")
        base_cases, masks, base_maps = [], [], []
        for row in rows:
            rid, label = row["id"], bool(row["mask_path"])
            truth, _ = evaluation_truth(row, size)
            values = legacy.read_map(cache, base_cfg, cached_rows[rid])
            point = image_diagnosis(values, truth, label, base_state["image"], base_state["pixel"])
            metrics = {"base": point, **{name: saved["cases"][name][rid] for name in final.METHODS}}
            files = None
            if rid in selected_ids:
                maps = {"base": values, **final.locked_maps(final_root, rid, lock, size)}
                for name, saved_point in metrics.items():
                    state = states[name]
                    if image_diagnosis(maps[name], truth, label, state["image"], state["pixel"]) != saved_point:
                        raise ValueError(f"Prediction and archived diagnostic differ for {category}/{rid}/{name}")
                rendered = final.render_case(stage, row, truth, maps, states, args.max_side)
                assets.update(stage / rendered[key] for key in ("original", "gt"))
                assets.update(stage / path for name in METHODS for path in rendered[name].values())
                files = {name: rendered[name] for name in METHODS}
                files["four_hr"].update(original=rendered["original"], gt=rendered["gt"])
            else:
                prediction = final.required(final_root / "predictions" / (rid + ".npz"))
                if heat.sha256(prediction) != lock["files"][rid]:
                    raise ValueError(f"Frozen LD prediction changed: {rid}")
            case = dict(id=rid, dataset="ld", category=category, filename=Path(row["image_path"]).name,
                        label=label, annotation_kind="bounding_box", in_gallery=files is not None)
            cases.append(dict(case, metrics=metrics, files=files))
            flat.extend(dict(case, method=name, **result) for name, result in metrics.items())
            base_cases.append(point)
            masks.append(truth)
            base_maps.append(values)
        points.append(base_category(category, rows, base_cases, masks, base_maps, base_state))
        for name in final.METHODS:
            point = saved["categories"][name]
            counts = Counter(case["outcome"] for case in saved["cases"][name].values())
            if (point["dataset"], point["category"], point["method"], point["images"]) != (
                    "ld", category, name, len(rows)) or any(point[key] != counts[key] for key in ("TP", "TN", "FP", "FN")):
                raise ValueError(f"Frozen LD category totals do not match the cohort: {category}/{name}")
            points.append(point)
        print(f"Evaluated {category}: {len(rows)} LD images", flush=True)

    summary = []
    for name in METHODS:
        group = [point for point in points if point["method"] == name]
        total = next(point for point in final.summaries.summarize(group) if point["dataset"] == "ld")
        summary.append(dict(method=name, **total, **{key: sum(point[key] for point in group)
            for key in ("small_components", "small_hits_source_threshold")}))
    paired = [dict(legacy.paired(cases, left, right), images=len(cases))
              for left, right in combinations(METHODS, 2)]
    data = dict(methods=METHODS, summary=summary, categories=points, cases=cases, thresholds=states,
                paired=paired, images=len(cases), sampling=sampling, image_fpr=cfg["image_fpr"],
                pixel_fpr=cfg["pixel_fpr"], epoch=decision["epoch"], text_strength=decision["text_strength"],
                provenance=dict(base_checkpoint=base_cfg["weight_path"], base_checkpoint_sha256=base_cfg["weight_sha256"],
                    base_prediction_lock_sha256=heat.sha256(cache / "predictions_lock.json"),
                    final_prediction_lock_sha256=lock_sha, eval_size=size, render_max_side=args.max_side))
    for name, records in (("summary", summary), ("per_category", points), ("per_image", flat), ("paired_transitions", paired)):
        csv_file(stage / (name + ".csv"), records)
    heat.write_json(stage / "analysis.json", data)
    heat.write_json(stage / "sampling.json", sampling)
    assets.update(render_layers(stage, final_root, cfg, lock_sha, selected, cases, args))
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = TEMPLATE.read_text(encoding="utf-8")
    for name, gallery in (("index.html", "false"), ("gallery.html", "true")):
        (stage / name).write_text(template.replace("__GALLERY_ONLY__", gallery).replace("__DATA__", encoded),
                                  encoding="utf-8")
    write_entry(stage / "HTML_ANALYSIS.html", "index.html")
    assets.update(path for path in stage.iterdir() if path.is_file())
    heat.pack_assets(stage, ARCHIVE, assets)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project-root", "final-dir", "work-dir", "output-dir", "dino-repo-dir", "dino-weights", "clip-weights"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    for name in ("base-ckpt", "base-cache-dir"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve())
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sample-fraction", type=float, default=.1)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--mode", choices=("run", "report"), default="run")
    parser.add_argument("--dino-layers", choices=("all", "official"), default="all")
    parser.add_argument("--export-dino-tokens", action="store_true")
    args = parser.parse_args()
    if not 0 < args.sample_fraction <= 1 or args.max_side < 64 or args.batch_size < 1 or args.workers < 0:
        parser.error("Invalid sample fraction, render size, batch size or worker count")
    args.base_cache_explicit = args.base_cache_dir is not None
    if args.base_cache_dir is None:
        args.base_cache_dir = args.project_root / "checkpoint" / "ld_base_distance_residual_v1"
    legacy.separate(args.work_dir, args.final_dir)
    if args.work_dir != args.base_cache_dir:
        legacy.separate(args.work_dir, args.base_cache_dir)
    legacy.separate(args.output_dir, args.final_dir, args.work_dir, args.base_cache_dir)
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new OUTPUT_DIR: {args.output_dir}")
    inputs = final.locked_inputs(args.final_dir, final.PAPER_LOCK)
    manifest = heat.read_json(args.final_dir / "manifest.json")
    source, targets = cohort(inputs, manifest)
    cache, base_cfg = base_predictions(args, inputs[0], source, targets)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ld-base-final-", dir=args.output_dir.parent) as temporary:
        stage = Path(temporary) / "report"
        stage.mkdir()
        export(stage, args.final_dir, inputs, targets, cache, base_cfg, args)
        if args.output_dir.exists():
            raise FileExistsError(f"Another report already created {args.output_dir}")
        stage.rename(args.output_dir)
    print(f"HTML: {args.output_dir / 'index.html'}\nZIP: {args.output_dir / ARCHIVE}", flush=True)


if __name__ == "__main__":
    main()
