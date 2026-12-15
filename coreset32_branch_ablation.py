#!/usr/bin/env python3
"""Frozen Coreset32 branch ablation. No training or writes to the parent run."""
from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import build_coreset32_ld_report as final
import coreset32_residual_experiment as core
import full_memory_residual_experiment as frozen
import render_four_dataset_heatmaps as heat
from build_coreset32_branch_report import build_report, contribution
from tools.text_ablation import evaluation_truth

# Endpoints are the two individual branches. Positive affine transforms of
# each endpoint would leave ranking and separately calibrated decisions intact.
RATIOS = {"distance": 0, "mix10": 10, "mix30": 30, "mix50": 50,
          "mix70": 70, "mix90": 90, "signed": 100}
NAMES = {"distance": "仅视觉距离", "signed": "仅双残差（保留正负）",
         "positive": "仅双残差（逐视图取正）", "fusion": "原方案融合",
         **{m: f"距离 {100-v}% ＋ 双残差 {v}%" for m, v in RATIOS.items() if m.startswith("mix")}}
OFFICIAL = {"distance": "full_hr", "fusion": "dual_hr"}


def combine(m, maps, scales):
    if m in maps:
        return maps[m]
    w = RATIOS[m] / 100
    result = (maps["distance"] - scales["distance"]["center"]) * ((1-w) / scales["distance"]["scale"])
    result += (maps["signed"] - scales["signed"]["center"]) * (w / scales["signed"]["scale"])
    return result


@torch.inference_mode()
def patch_scores(data, model, decision, device):
    batch = {k: torch.as_tensor(data[k], device=device)[None].float()
             for k in ("residual", "distance", "four_distance", "boxes")}
    scale = torch.tensor(decision["rms"], device=device, dtype=torch.float32)
    d, _, t = frozen.view_maps(batch, model, scale, decision["text_calibration"])
    scores = torch.cat([d, t], 2)[0].cpu().numpy()
    if not np.isfinite(scores).all() or scores.shape[:2] != (5, 2):
        raise ValueError("Invalid branch scores")
    return dict(scores=scores, boxes=batch["boxes"][0].cpu().numpy())


@torch.inference_mode()
def stitch(data, size, beta):
    # Reuse the exact global/local geometry. Positive evidence is clipped in
    # each view, before interpolation, averaging and Hann overlap blending.
    scores = torch.from_numpy(data["scores"])[None]
    views = torch.cat([scores, scores[:, :, 1:].clamp_min(0)], 2)
    boxes = torch.from_numpy(data["boxes"])[None]
    d, t, p = frozen.fuse_views(views, boxes, size, True, beta)[0].numpy()
    return dict(distance=d, signed=t, positive=p)


def cache_patches(args, cfg, decision, rows, refs, identity):
    root, work = args.final_dir, args.work_dir
    index = work / "branch_lock.json"
    if index.is_file():
        lock = heat.read_json(index)
        if lock["identity"] != identity or set(lock["files"]) != {r["id"] for r in rows}:
            raise ValueError("Branch lock differs from the requested experiment")
        return lock
    if args.mode == "report":
        raise FileNotFoundError("No branch lock. First run with PIPELINE_MODE=run.")
    source = heat.read_json(root / "source_lock.json")
    if source["identity"] != dict(config=heat.fingerprint(cfg), decision=None):
        raise ValueError("VisA features belong to a different configuration")
    device = torch.device(args.device)
    model, _ = frozen.load_selected(root, cfg, device)
    extractor, files = None, {}
    try:
        for key, group in frozen.grouped(rows).items():
            name = "__".join(key)
            paths = {r["id"]: frozen.artifact_path(work, r, "patches") for r in group}
            pending = [r for r in group if not frozen.published(paths[r["id"]], identity)]
            need_dino = any(r["partition"] == "eval" or not frozen.artifact_path(
                root, r, "source").is_file() for r in pending)
            if need_dino:
                if extractor is None:
                    if frozen.backbone_hash(args.dino_repo_dir) != cfg["backbone_code"]:
                        raise ValueError("DINO implementation differs from frozen run")
                    runtime = dict(cfg, dino_repo_dir=str(args.dino_repo_dir), dino_weights=str(args.dino_weights))
                    extractor = frozen.FrozenDinoExtractor(runtime, device)
                # bank_for can build a missing bank. Require both files here.
                for filename in ("index.json", "coreset.npz"):
                    final.required(root / "banks" / name / filename)
                pools = core.bank_for(root, cfg, key, refs[name], extractor)
            for n, row in enumerate(pending, 1):
                rid = row["id"]
                src = frozen.artifact_path(root, row, "source")
                if row["partition"] != "eval" and src.is_file():
                    data = frozen.artifact_read(src, source["files"][rid])
                    origin = "source_cache"
                else:
                    if row["partition"] != "eval":
                        print(f"Missing VisA feature {rid}. Recomputing from frozen DINO and original bank.")
                    features, pixels = frozen.query_views(extractor, row)
                    residual, distance, four = core.residual_views(features, pools, extractor.projection, cfg)
                    data = dict(residual=residual, distance=distance, four_distance=four,
                                boxes=frozen.normalized_boxes(pixels, row["native_size"]))
                    origin = "frozen_replay"
                path = paths[rid]
                frozen.atomic_npz(path, **patch_scores(data, model, decision, device))
                frozen.immutable(path.with_suffix(".json"), dict(identity=identity, sha=heat.sha256(path), origin=origin))
                if n == 1 or n % 25 == 0 or n == len(pending):
                    print(f"Frozen branch replay {name} {n}/{len(pending)} pending")
            if need_dino:
                del pools
            for rid, path in paths.items():
                files[rid] = heat.read_json(path.with_suffix(".json"))["sha"]
    finally:
        if extractor is not None:
            extractor.close()
    lock = dict(identity=identity, files=files)
    frozen.immutable(index, lock)
    return lock


def read_maps(work, row, lock, size, beta):
    data = frozen.artifact_read(frozen.artifact_path(work, row, "patches"), lock["files"][row["id"]])
    return stitch(data, size, beta)


def calibrate(work, cfg, decision, val, cal, lock):
    path = work / "source_decision.json"
    lock_sha = heat.fingerprint(lock)
    if path.is_file():
        saved = heat.read_json(path)
        if saved["branch_lock"] != lock_sha:
            raise ValueError("Source decisions belong to another branch lock")
        return saved
    print(f"VisA only: {len(cal)} CAL normal images for scales and thresholds, {len(val)} VAL for sweep")
    def source_maps(rows, size):
        result = {m: np.empty((len(rows), size, size), np.float32) for m in ("distance", "signed", "positive")}
        for i, row in enumerate(rows):
            if row["dataset"] != "visa" or row["partition"] not in ("train", "val"):
                raise ValueError("Only VisA is allowed for calibration and selection")
            frozen.unchanged(row, masks=True)
            for m, values in read_maps(work, row, lock, size, cfg["high_weight"]).items():
                result[m][i] = values
        return result

    normal = source_maps(cal, cfg["eval_size"])
    def pixels(values):
        return values.reshape(len(cal), -1)[:, ::max(1, cfg["eval_size"]**2 // 8192)].ravel()

    scales = {}
    for m in ("distance", "signed"):
        q1, mid, q3 = np.quantile(pixels(normal[m]), [.25, .50, .75])
        if not q3 > q1:
            raise ValueError(f"Zero normal VisA IQR for {m}")
        scales[m] = dict(center=float(mid), scale=float(q3-q1))
    thresholds = {m: decision["thresholds"][old] for m, old in OFFICIAL.items()}
    for m in NAMES:
        if m in OFFICIAL:
            continue
        values = combine(m, normal, scales)
        maxima = values.max(axis=(1, 2))
        sampled = pixels(values)
        image = float(np.quantile(maxima, 1-cfg["image_fpr"], method="higher"))
        pixel = float(np.quantile(sampled, 1-cfg["pixel_fpr"], method="higher"))
        thresholds[m] = dict(image=image, pixel=pixel, normal_images=len(cal),
                             observed_cal_image_fpr=float(np.mean(maxima > image)),
                             observed_cal_pixel_fpr=float(np.mean(sampled > pixel)))
    del normal, values
    size = cfg["selection_size"]
    validation = source_maps(val, size)
    masks = [evaluation_truth(r, size)[0] for r in val]
    categories = [r["category"] for r in val]
    scores = {}
    for m in RATIOS:
        point = frozen.scores.metric_point(masks, combine(m, validation, scales), categories, cfg["pixel_fpr"])
        scores[m] = {k: point[k] for k in ("P_AP", "PRO_exact")}
        scores[m]["quality"] = frozen.quality(point)
        print(f"VisA VAL {m}  quality={scores[m]['quality']:.6f}")
    selected = max(scores, key=lambda m: (scores[m]["quality"], -RATIOS[m]))
    result = dict(branch_lock=lock_sha, scales=scales, thresholds=thresholds, val=scores,
                  selected=selected, val_size=size, n_cal=len(cal), n_val=len(val),
                  image_fpr=cfg["image_fpr"], pixel_fpr=cfg["pixel_fpr"],
                  strength=decision["text_strength"], beta=cfg["high_weight"], epoch=decision["epoch"],
                  snapshot=decision["snapshot_sha"], original_lock=final.PAPER_LOCK)
    frozen.immutable(path, result)
    return result


def target_maps(args, row, cfg, original, lock, strength):
    size = cfg["eval_size"]
    maps = read_maps(args.work_dir, row, lock, size, cfg["high_weight"])
    old = final.locked_maps(args.final_dir, row["id"], original, size)
    d, f = old["full_hr"], old["dual_hr"]
    if d.min() < 0 or (f-d).min() < -2e-6:
        raise ValueError(f"Invalid nonnegative score decomposition for {row['id']}")
    # These checks quantify hardware/precision drift. Attribution always uses
    # both published maps, never a subtraction across two different runs.
    errors = dict(distance=float(np.max(np.abs(maps["distance"]-d))),
                  increment=float(np.max(np.abs(strength*maps["positive"]-(f-d)))))
    maps.update(distance=d, fusion=f)
    return maps, errors


def evaluate_method(rows, masks, labels, maps, state, method, old):
    cases = [frozen.image_diagnosis(v, truth, bool(label), state["image"], state["pixel"])
             for v, truth, label in zip(maps, masks, labels)]
    if method in OFFICIAL:
        key = OFFICIAL[method]
        if any(p != old["cases"][key][r["id"]] for p, r in zip(cases, rows)):
            raise ValueError(f"Image diagnostics differ from sealed {method} evaluation")
        return dict(old["categories"][key], method=method), cases
    point = frozen.corrected_metrics(masks, maps, labels, state["pixel"])
    if not masks.any():
        point["F1_best"] = None
    counts = Counter(c["outcome"] for c in cases)
    dice = [c["dice"] for c in cases if c["dice"] is not None]
    normal, abnormal = int((~labels).sum()), int(labels.sum())
    point.update(dataset=rows[0]["dataset"], category=rows[0]["category"], method=method,
                 annotation_kind=old["categories"]["full_hr"]["annotation_kind"],
                 normal_references=old["categories"]["full_hr"]["normal_references"],
                 normal_images=normal, abnormal_images=abnormal,
                 empty_masks=sum(c["empty_anomaly_mask"] for c in cases),
                 image_FPR=counts["FP"]/normal if normal else None,
                 image_recall=counts["TP"]/abnormal if abnormal else None,
                 mean_dice=float(np.mean(dice)) if dice else None,
                 **{k: counts[k] for k in ("TP", "TN", "FP", "FN")})
    return point, cases


def evaluate(args, cfg, original, rows, lock, source):
    size, work = cfg["eval_size"], args.work_dir
    points, cases = [], []
    for key, group in frozen.grouped(rows).items():
        name = "__".join(key)
        old_file = args.final_dir / "metrics" / f"{name}.json"
        old = heat.read_json(old_file)
        hashes = {r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r in group}
        if old["identity"] != dict(lock=final.PAPER_LOCK, masks=hashes):
            raise ValueError(f"Target GT or original evaluation changed for {key}")
        ident = dict(source=heat.fingerprint(source), original=heat.sha256(old_file))
        folder = work / "metrics" / name
        missing = [m for m in NAMES if not (folder / (m+".json")).is_file()]
        if missing:
            if args.mode == "report":
                raise FileNotFoundError(f"Incomplete metrics in {name}. Resume with PIPELINE_MODE=run.")
            print(f"Evaluating {name}  {len(group)} images  {len(missing)} remaining methods")
            masks = np.stack([evaluation_truth(r, size)[0] for r in group])
            labels = np.array([bool(r["mask_path"]) for r in group])
            arrays = {m: np.empty(masks.shape, np.float32) for m in (*OFFICIAL, "signed", "positive")}
            info = []
            for i, row in enumerate(group):
                maps, errors = target_maps(args, row, cfg, original, lock, source["strength"])
                for m in arrays:
                    arrays[m][i] = maps[m]
                info.append(dict(id=row["id"], dataset=key[0], category=key[1], label=bool(labels[i]),
                                 filename=Path(row["image_path"]).name, replay=errors,
                                 share=contribution(maps, masks[i], source["thresholds"]["fusion"]["pixel"])))
            frozen.immutable(folder / "shares.json", dict(identity=ident, cases=info))
            for method in missing:
                values = combine(method, arrays, source["scales"])
                point, results = evaluate_method(group, masks, labels, values,
                                                 source["thresholds"][method], method, old)
                frozen.immutable(folder / (method+".json"), dict(identity=ident, point=point, cases=results))
                print(f"  {method}  I-AUROC={point['I_AUROC']}  P-AP={point['P_AP']}")
                del values
            del arrays, masks
        data = heat.read_json(folder / "shares.json")
        if data["identity"] != ident or [c["id"] for c in data["cases"]] != [r["id"] for r in group]:
            raise ValueError(f"Stale contribution rows for {name}")
        for case in data["cases"]:
            case["metrics"] = {}
        for m in NAMES:
            result = heat.read_json(folder / (m+".json"))
            if result["identity"] != ident or len(result["cases"]) != len(group):
                raise ValueError(f"Stale method evaluation for {name}/{m}")
            points.append(result["point"])
            for case, metric in zip(data["cases"], result["cases"]):
                case["metrics"][m] = metric
        cases.extend(data["cases"])
    return points, cases


def run(args):
    root, work = args.final_dir.resolve(), args.work_dir.resolve()
    if root == work or root in work.parents or work in root.parents:
        raise ValueError("Use a separate WORK_DIR outside the frozen run")
    if not 64 <= args.max_side <= 2048:
        raise ValueError("MAX_SIDE must be between 64 and 2048")
    cfg, decision, original, _, rows = final.locked_inputs(root, final.PAPER_LOCK)
    settings = Namespace(datasets=",".join(heat.TARGETS), categories="", seed=cfg["seed"],
                         sample_fraction=args.sample_fraction, limit_per_category=0)
    _, gallery, sampling = heat.select_samples(rows, settings)
    all_rows = heat.read_json(root / "manifest.json")
    frozen.validate_rows(all_rows, cfg["calibration_ids"])
    _, val, cal = frozen.source_parts(all_rows, cfg["calibration_ids"])
    if heat.sha256(root / "references.json") != cfg["references_sha"]:
        raise ValueError("Normal reference manifest changed")
    refs = heat.read_json(root / "references.json")
    if (decision["text_strength"], cfg["high_weight"]) != (.1, .25):
        raise ValueError("Expected published Coreset32 fusion settings")
    runtime = {name: heat.sha256(frozen.REPO / name) for name in core.CODE}
    if cfg["code"] != runtime:
        changed = [name for name, sha in runtime.items() if cfg["code"].get(name) != sha]
        raise ValueError(f"Frozen scoring code differs from the sealed experiment: {changed}")
    identity = dict(version=1, parent=final.PAPER_LOCK, source_lock=decision["source_lock"],
                    code=heat.sha256(__file__), methods=list(NAMES), ratios=RATIOS,
                    runtime=runtime)
    lock = cache_patches(args, cfg, decision, rows+val+cal, refs, identity)
    if args.mode == "report" and not (work / "source_decision.json").is_file():
        raise FileNotFoundError("Source decision is missing. Resume with PIPELINE_MODE=run.")
    source = calibrate(work, cfg, decision, val, cal, lock)
    points, cases = evaluate(args, cfg, original, rows, lock, source)

    def gallery_maps(row):
        maps, _ = target_maps(args, row, cfg, original, lock, source["strength"])
        return {m: combine(m, maps, source["scales"]) for m in NAMES}

    build_report(work, gallery, sampling, points, cases, source, NAMES, RATIOS,
                 gallery_maps, cfg["eval_size"], args.max_side)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("final-dir", "work-dir", "dino-repo-dir", "dino-weights"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=("run", "report"), default="run")
    parser.add_argument("--sample-fraction", type=float, default=.1)
    parser.add_argument("--max-side", type=int, default=384)
    run(parser.parse_args())
