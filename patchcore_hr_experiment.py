#!/usr/bin/env python3
"""Frozen v1 versus DINO PatchCore-style HR normal-memory comparison.

The original experiment is read-only. Every arm retains one global and four
native local views. Normal memory fitting is not neural network training.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

import render_four_dataset_heatmaps as heat
from tools.patchcore_hr import METHODS, MEMORY_METHODS, make_bank, score_views, stable_seed, image_diagnosis
from tools.residual_text_runtime import FrozenDinoExtractor, make_record, unchanged, normalized_boxes, atomic_npz

REPO = Path(__file__).resolve().parent
PROTOCOL = "dino_hr_patchcore_normal_memory_comparison_v1"
CODE = ("patchcore_hr_experiment.py", "tools/patchcore_hr.py", "run_patchcore_hr_comparison.sh",
        "render_four_dataset_heatmaps.py", "build_four_dataset_dashboard.py",
        "tools/residual_text_runtime.py", "tools/residual_text.py", "tools/reference_highres.py",
        "tools/text_ablation.py", "residual_text_experiment.py", "tools/vlm_next_diagnostics.py")


def grouped(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["dataset"], row["category"]].append(row)
    return dict(sorted(result.items()))


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if heat.read_json(path) != value:
            raise ValueError(f"Immutable artifact differs: {path}; use NEW WORK_DIR")
    else:
        heat.write_json(path, value)


def baseline_state(args):
    return heat.load_run(args.base_work_dir, args.seed, args.until_epoch)


def normal_catalog(base_cfg, keys, roots):
    from Datasets import DATASET_REGISTRY
    result = []
    for dataset, category in keys:
        print(f"Catalog normal TRAIN: {dataset}/{category}", flush=True)
        cls, splits, default = DATASET_REGISTRY[dataset]
        data = cls(source=roots.get(dataset, default), classname=category, split=splits.TRAIN,
                   resize=base_cfg["image_size"], imagesize=base_cfg["image_size"])
        for _, state, image, mask in data.data_to_iterate:
            if mask or str(state).lower() not in ("good", "normal", "ok"):
                continue
            result.append(make_record(dataset, category, image, None, "reference"))
    return result


def prepare(args, supplied_candidates=None):
    if min(args.bank_budget, args.candidate_limit, args.projection_dim, args.query_chunk, args.bank_chunk, args.num_shards) < 1:
        raise ValueError("Budgets, search chunks and shards must be positive")
    if args.bank_budget < 2 or args.candidate_limit < args.bank_budget or args.normal_count <= 4:
        raise ValueError("Require normal-count >4 and candidate-limit >= bank-budget >=2")
    if not 0 < args.image_fpr < 1 or not 0 < args.pixel_fpr < 1:
        raise ValueError("FPR targets must be in (0,1)")
    root, base = Path(args.work_dir).resolve(), Path(args.base_work_dir).resolve()
    if root == base or root.is_relative_to(base) or base.is_relative_to(root):
        raise ValueError("Use a separate WORK_DIR outside the original experiment")
    cfg, targets, predictions, lock, baseline_thresholds, horizon = baseline_state(args)
    if cfg.get("reference_count") != 4 or {r["dataset"] for r in targets} != set(heat.TARGETS):
        raise ValueError("Baseline must be the complete four-dataset K=4 experiment")
    for name, expected in cfg.get("code", {}).items():
        if heat.sha256(REPO / name) != expected:
            raise ValueError(f"Baseline sealed code changed: {name}")
    if heat.sha256(base / "references.json") != cfg["references_sha"]:
        raise ValueError("Original references changed")
    manifest = heat.read_json(base / "manifest.json")
    ids = set(cfg["calibration_ids"])
    calibration = [r for r in manifest if r["id"] in ids]
    if (not calibration or {r["id"] for r in calibration} != ids or
            any(r["dataset"] != "visa" or r["mask_path"] or r["partition"] not in ("train", "val") for r in calibration)):
        raise ValueError("Need original source-only normal CAL images, independent of reference images")
    selected_rows = calibration+targets
    for row in selected_rows:
        for field in ("id", "dataset", "category"):
            heat.component(row[field])
    keys = grouped(selected_rows)
    roots = json.loads(args.data_roots)
    if not isinstance(roots, dict) or set(roots)-set(("visa",)+heat.TARGETS):
        raise ValueError("DATA_ROOTS_JSON must map visa/mvtec/btad/mpdd/ld to roots")
    candidates = normal_catalog(cfg, keys, roots) if supplied_candidates is None else supplied_candidates
    candidates = grouped(candidates)
    references = grouped(heat.read_json(base / "references.json"))
    excluded = {r["rgb_sha"] for r in manifest}
    owners, selected = {}, {}
    for key in keys:
        original = references.get(key, [])
        if len(original) != 4:
            raise ValueError(f"Missing original four references: {key}")
        chosen, seen = [], set()
        extras = sorted(candidates.get(key, []), key=lambda r: heat.fingerprint([args.memory_seed, "more_normals", r["rgb_sha"]]))
        for row in original+extras:
            if row["mask_path"] or row["partition"] != "reference":
                raise ValueError("Only known normal TRAIN images may enter the memory")
            content = row["rgb_sha"]
            if content in excluded:
                if row in original:
                    raise ValueError("Original reference duplicates a query/CAL image")
                continue
            if content in seen:
                continue
            if content in owners and owners[content] != key:
                if row in original:
                    raise ValueError("Original normal reference content crosses datasets/categories")
                continue
            unchanged(row)
            owners[content] = key
            seen.add(content)
            chosen.append(row)
            if len(chosen) == args.normal_count:
                break
        if chosen[:4] != original:
            raise ValueError("Nested memory must start with the exact original four references")
        selected["__".join(key)] = chosen
        print(f"References {key}: original=4, expanded={len(chosen)}/{args.normal_count}", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    immutable(root / "manifest.json", selected_rows)
    immutable(root / "normal_references.json", selected)
    fields = ("dino_repo_dir", "dino_model_name", "dino_weights", "dino_sha", "backbone_code", "layers", "input_dim",
              "feature_dim", "data_seed", "image_size", "patch_size", "eval_size", "tile_fraction", "high_weight", "precision")
    new = {name: cfg[name] for name in fields}
    new.update(protocol=PROTOCOL, base_work_dir=str(base), seed=args.seed, horizon=horizon,
        torch_version=str(torch.__version__), numpy_version=np.__version__,
        memory_storage="FP16 original normalized vectors; renormalized FP32 exact search; no residual reconstruction",
        normal_count=args.normal_count, memory_seed=args.memory_seed, bank_budget=args.bank_budget,
        candidate_limit=args.candidate_limit, projection_dim=args.projection_dim,
        query_chunk=args.query_chunk, bank_chunk=args.bank_chunk, num_shards=args.num_shards,
        image_fpr=args.image_fpr, pixel_fpr=args.pixel_fpr, methods=list(METHODS),
        manifest_sha=heat.sha256(root / "manifest.json"), references_sha=heat.sha256(root / "normal_references.json"),
        baseline_config_sha=heat.sha256(base / "config.json"), baseline_manifest_sha=heat.sha256(base / "manifest.json"),
        baseline_lock_sha=heat.sha256(predictions / "locked.json"), baseline_references_sha=heat.sha256(base / "references.json"),
        baseline_pixel_thresholds=baseline_thresholds,
        baseline_source_seal_sha=heat.sha256(base / "sealed_source.json"),
        baseline_normal_stats_sha=heat.sha256(base / "normal_stats.json"),
        baseline_selection_sha=heat.sha256(base / "decisions" / f"seed{args.seed}" / f"through{horizon}" / "selection.json"),
        code={name: heat.sha256(REPO / name) for name in CODE},
        geometry="one global + four native crops; same layers/resolution and global-local score fusion as v1",
        scoring="per-layer original-space Euclidean 1-NN; mean layers then same five-view fusion; image=max(final map)",
        calibration="source normal CAL only; separate image/pixel higher-quantile thresholds; target FPR is not guaranteed")
    immutable(root / "config.json", new)
    return new


def config(root):
    root = Path(root)
    cfg = heat.read_json(root / "config.json")
    if cfg["protocol"] != PROTOCOL:
        raise ValueError("Wrong protocol")
    for name, expected in cfg["code"].items():
        if heat.sha256(REPO / name) != expected:
            raise ValueError(f"Code changed: {name}; use NEW WORK_DIR")
    for name, expected in (("manifest.json", cfg["manifest_sha"]), ("normal_references.json", cfg["references_sha"])):
        if heat.sha256(root / name) != expected:
            raise ValueError("Comparison manifest/references changed")
    base = Path(cfg["base_work_dir"])
    for name, expected in (("config.json", cfg["baseline_config_sha"]), ("manifest.json", cfg["baseline_manifest_sha"]),
                           ("references.json", cfg["baseline_references_sha"]), ("sealed_source.json", cfg["baseline_source_seal_sha"]),
                           ("normal_stats.json", cfg["baseline_normal_stats_sha"])):
        if heat.sha256(base / name) != expected:
            raise ValueError("Original experiment input changed")
    _, _, folder, _, _, _ = heat.load_run(base, cfg["seed"], cfg["horizon"])
    if heat.sha256(folder / "locked.json") != cfg["baseline_lock_sha"]:
        raise ValueError("Original prediction lock changed")
    return cfg


class MemoryRunner:
    def __init__(self, root, cfg, device):
        self.root, self.cfg, self.device = Path(root), cfg, device
        self.references = heat.read_json(self.root / "normal_references.json")
        self.extractor = None

    def views(self, row):
        unchanged(row)
        if self.extractor is None:
            dino = Path(self.cfg["dino_repo_dir"])
            if heat.fingerprint({str(p.relative_to(dino)): heat.sha256(p) for p in sorted(dino.rglob("*.py"))}) != self.cfg["backbone_code"]:
                raise ValueError("Frozen DINO source changed")
            self.extractor = FrozenDinoExtractor(self.cfg, self.device)
        with Image.open(row["image_path"]) as image:
            views, boxes = self.extractor.views(image.convert("RGB"))
        return torch.stack(views), normalized_boxes(boxes, row["native_size"])

    def banks(self, key):
        name = "__".join(key)
        folder = self.root / "banks" / name
        metadata = folder / "banks.json"
        references = self.references[name]
        for row in references:
            unchanged(row)
        if metadata.exists():
            record = heat.read_json(metadata)
            if record["fingerprint"] != heat.fingerprint(self.cfg):
                raise ValueError("Memory bank belongs to a different configuration")
            for filename, expected in record["files"].items():
                if heat.sha256(folder / filename) != expected:
                    raise ValueError("Frozen memory bank changed")
        else:
            folder.mkdir(parents=True, exist_ok=True)
            encoding_started = time.perf_counter()
            normal = []
            for index, row in enumerate(references, 1):
                normal.append(self.views(row)[0].cpu().half())
                if index == 1 or index % 8 == 0 or index == len(references):
                    print(f"Encode normal {name}: {index}/{len(references)} (all five HR views)", flush=True)
            normal = torch.stack(normal)
            encoding_seconds = time.perf_counter()-encoding_started
            files, methods = {}, {}
            started = time.perf_counter()
            for method in MEMORY_METHODS:
                values, audit = make_bank(normal, method, self.cfg,
                    stable_seed(self.cfg["memory_seed"], key), self.device)
                path = folder / (method["id"]+".npz")
                atomic_npz(path, **values)
                files[path.name] = heat.sha256(path)
                methods[method["id"]] = dict(actual_reference_images=4 if method["references"] == 4 else len(references), pools=audit,
                                             array_bytes=sum(v.nbytes for k, v in values.items() if "indices" not in k))
                print(f"Bank {name}/{method['id']}: {sum(r['selected'] for r in audit)} vectors across layers/scales", flush=True)
            record = dict(fingerprint=heat.fingerprint(self.cfg), references=[r["id"] for r in references],
                          files=files, methods=methods, normal_encoding_seconds=encoding_seconds,
                          selection_seconds=time.perf_counter()-started)
            immutable(metadata, record)
        result = {}
        for method in MEMORY_METHODS:
            with np.load(folder / (method["id"]+".npz"), allow_pickle=False) as archive:
                result[method["id"]] = {name: archive[name].copy() for name in archive.files if "indices" not in name}
        return result, heat.sha256(metadata)

    def predict(self, row, banks):
        views, boxes = self.views(row)
        return {name: score_views(views, boxes, bank, self.cfg, self.device) for name, bank in banks.items()}

    def close(self):
        if self.extractor is not None:
            self.extractor.close()
            self.extractor = None


@torch.inference_mode()
def baseline_source_maps(cfg, rows, device):
    """Read selected v1 heads and original source features; never export/train."""
    import train_test_four_datasets as native
    root = Path(cfg["base_work_dir"])
    with native.runtime():
        f = native.f
        old = f.config(root)
        decision, models = f.locked_models(root, old, cfg["seed"], cfg["horizon"], device)
        state = decision["arms"]["D"]
        scale = f.scale_for(root, old, "D", device)
        for row in rows:
            batch = native.base.batch_to(f.Features(root, old, [row], "D", False)[0], device)
            visual = native.base.calibrated_map(models["D"]["density"], "density", batch, scale, "HR", state["density_calibration"])
            text = native.base.calibrated_map(models["D"]["text"], "text", batch, scale, "HR", state["text_calibration"])
            maps = {}
            for name, value in (("v1_visual", visual), ("v1_full", f.positive_text_fusion(visual, text, state["strength"]))):
                maps[name] = f.fuse_views(value, batch["boxes"], old["eval_size"], True, old["high_weight"])[0, 0].cpu().numpy()
            yield row["id"], maps


def prediction_identity(cfg, bank_sha, threshold_sha=None):
    return dict(fingerprint=heat.fingerprint(cfg), banks_sha=bank_sha, thresholds_sha=threshold_sha)


def save_prediction(path, maps, identity):
    if set(maps) != {m["id"] for m in METHODS}:
        raise ValueError("Incomplete comparison predictions")
    atomic_npz(path, **{k: np.asarray(v, np.float32) for k, v in maps.items()})
    immutable(path.with_suffix(".json"), dict(identity=identity, sha=heat.sha256(path)))


def read_prediction(path, cfg, identity=None, expected_sha=None):
    sidecar = heat.read_json(path.with_suffix(".json"))
    actual = heat.sha256(path)
    if sidecar["sha"] != actual or (expected_sha is not None and actual != expected_sha):
        raise ValueError("Prediction changed after writing/locking")
    if identity is not None and sidecar["identity"] != identity:
        raise ValueError("Stale prediction identity")
    with np.load(path, allow_pickle=False) as archive:
        maps = {name: archive[name].copy() for name in archive.files}
    if set(maps) != {m["id"] for m in METHODS} or any(v.shape != (cfg["eval_size"],)*2 or not np.isfinite(v).all() for v in maps.values()):
        raise ValueError("Invalid prediction arrays")
    return maps


def verify_calibration(root, cfg):
    root = Path(root)
    lock = heat.read_json(root / "calibration" / "locked.json")
    if lock["fingerprint"] != heat.fingerprint(cfg) or heat.sha256(root / "thresholds.json") != lock["thresholds_sha"]:
        raise ValueError("Source calibration changed")
    for relative, expected in lock["files"].items():
        if heat.sha256(root / relative) != expected:
            raise ValueError("Locked calibration/bank file changed")
    return heat.read_json(root / "thresholds.json")


def bank_files(root, keys):
    files = {}
    for key in keys:
        folder = Path(root) / "banks" / "__".join(key)
        record = heat.read_json(folder / "banks.json")
        for path in [folder / "banks.json"]+[folder / name for name in record["files"]]:
            files[path.relative_to(root).as_posix()] = heat.sha256(path)
    return files


def calibrate(args):
    root, device = Path(args.work_dir), torch.device(args.device)
    cfg = config(root)
    if (root / "calibration" / "locked.json").exists():
        return verify_calibration(root, cfg)
    rows = [r for r in heat.read_json(root / "manifest.json") if r["partition"] != "eval"]
    print(f"Reuse v1 selected Flow/Text snapshots for {len(rows)} original source CAL images; no head training.", flush=True)
    folder = root / "calibration" / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    pending = [r for r in rows if not (folder / (r["id"]+".json")).exists()]
    old = dict(baseline_source_maps(cfg, pending, device)) if pending else {}
    runner = MemoryRunner(root, cfg, device)
    try:
        for key, queries in grouped(rows).items():
            banks, bank_sha = runner.banks(key)
            for row in queries:
                path = folder / (row["id"]+".npz")
                identity = prediction_identity(cfg, bank_sha)
                if path.with_suffix(".json").exists():
                    read_prediction(path, cfg, identity)
                    continue
                maps = runner.predict(row, banks)
                maps.update(old[row["id"]])
                save_prediction(path, maps, identity)
    finally:
        runner.close()
    image_values, pixel_values = defaultdict(list), defaultdict(list)
    files = bank_files(root, grouped(rows))
    for row in rows:
        path = folder / (row["id"]+".npz")
        maps = read_prediction(path, cfg)
        for name, values in maps.items():
            image_values[name].append(float(values.max()))
            pixel_values[name].append(values.ravel()[::max(1, values.size//8192)])
        for item in (path, path.with_suffix(".json")):
            files[item.relative_to(root).as_posix()] = heat.sha256(item)
    thresholds = {}
    for method in METHODS:
        name = method["id"]
        pixels = np.concatenate(pixel_values[name])
        iqr = float(np.quantile(pixels, .75)-np.quantile(pixels, .25))
        thresholds[name] = dict(image=float(np.quantile(image_values[name], 1-cfg["image_fpr"], method="higher")),
            pixel=float(np.quantile(pixels, 1-cfg["pixel_fpr"], method="higher")), display_scale=max(iqr, 1e-6),
            normal_images=len(rows), observed_cal_image_fpr=float(np.mean(np.asarray(image_values[name]) > np.quantile(image_values[name], 1-cfg["image_fpr"], method="higher"))))
    immutable(root / "thresholds.json", thresholds)
    immutable(root / "calibration" / "locked.json", dict(fingerprint=heat.fingerprint(cfg), files=files,
        thresholds_sha=heat.sha256(root / "thresholds.json"),
        note="Normal source CAL only; > threshold; target image FPR is not guaranteed; no target GT selection"))
    print(f"Source calibration locked: {len(rows)} normal images; image FPR target={cfg['image_fpr']}; no target masks read", flush=True)
    return thresholds


def predict(args):
    root, device = Path(args.work_dir), torch.device(args.device)
    cfg = config(root)
    verify_calibration(root, cfg)
    if not 0 <= args.shard_id < cfg["num_shards"]:
        raise ValueError("Invalid shard")
    rows = [r for r in heat.read_json(root / "manifest.json") if r["partition"] == "eval"]
    old_cfg, _, old_folder, old_lock, _, _ = heat.load_run(cfg["base_work_dir"], cfg["seed"], cfg["horizon"])
    folder = root / "predictions"
    folder.mkdir(exist_ok=True)
    runner = MemoryRunner(root, cfg, device)
    try:
        for index, (key, queries) in enumerate(grouped(rows).items()):
            if index % cfg["num_shards"] != args.shard_id:
                continue
            banks, bank_sha = runner.banks(key)
            identity = prediction_identity(cfg, bank_sha, heat.sha256(root / "thresholds.json"))
            for query_index, row in enumerate(queries, 1):
                path = folder / (row["id"]+".npz")
                if path.with_suffix(".json").exists():
                    read_prediction(path, cfg, identity)
                    continue
                if (folder / "locked.json").exists():
                    raise ValueError("Cannot regenerate locked predictions")
                maps = runner.predict(row, banks)
                baseline = heat.load_scores(row, old_cfg, old_folder, old_lock)
                maps.update(v1_visual=baseline["visual"], v1_full=baseline["full"])
                save_prediction(path, maps, identity)
                if query_index == 1 or query_index % 10 == 0 or query_index == len(queries):
                    print(f"Predict HR {key}: {query_index}/{len(queries)}", flush=True)
            print(f"Predicted {key}: {len(queries)} images; all six HR arms", flush=True)
    finally:
        runner.close()


def lock_predictions(args):
    root = Path(args.work_dir)
    cfg = config(root)
    verify_calibration(root, cfg)
    rows = [r for r in heat.read_json(root / "manifest.json") if r["partition"] == "eval"]
    files = bank_files(root, grouped(rows))
    for row in rows:
        bank_sha = heat.sha256(root / "banks" / (row["dataset"]+"__"+row["category"]) / "banks.json")
        path = root / "predictions" / (row["id"]+".npz")
        read_prediction(path, cfg, prediction_identity(cfg, bank_sha, heat.sha256(root / "thresholds.json")))
        for item in (path, path.with_suffix(".json")):
            files[item.relative_to(root).as_posix()] = heat.sha256(item)
    immutable(root / "predictions" / "locked.json", dict(fingerprint=heat.fingerprint(cfg), files=files,
        calibration_sha=heat.sha256(root / "calibration" / "locked.json"),
        ids=[r["id"] for r in rows], methods=[m["id"] for m in METHODS]))
    print("All four datasets/six arms locked before target GT decoding", flush=True)


def verify_predictions(root, cfg):
    root = Path(root)
    verify_calibration(root, cfg)
    lock = heat.read_json(root / "predictions" / "locked.json")
    rows = [r for r in heat.read_json(root / "manifest.json") if r["partition"] == "eval"]
    if (lock["fingerprint"] != heat.fingerprint(cfg) or set(lock["ids"]) != {r["id"] for r in rows}
            or lock["methods"] != [m["id"] for m in METHODS]
            or lock["calibration_sha"] != heat.sha256(root / "calibration" / "locked.json")):
        raise ValueError("Incomplete or stale prediction lock")
    expected = set(bank_files(root, grouped(rows)))
    expected.update(f"predictions/{r['id']}{suffix}" for r in rows for suffix in (".npz", ".json"))
    if set(lock["files"]) != expected:
        raise ValueError("Prediction lock coverage differs")
    for relative, expected_sha in lock["files"].items():
        if heat.sha256(root / relative) != expected_sha:
            raise ValueError("Locked prediction/bank changed")
    return rows, lock


def evaluate(args):
    from tools.text_ablation import corrected_metrics, evaluation_truth
    root = Path(args.work_dir)
    cfg = config(root)
    if not 0 <= args.shard_id < cfg["num_shards"]:
        raise ValueError("Invalid evaluation shard")
    rows, lock = verify_predictions(root, cfg)
    thresholds = heat.read_json(root / "thresholds.json")
    for index, (key, queries) in enumerate(grouped(rows).items()):
        if index % cfg["num_shards"] != args.shard_id:
            continue
        folder = root / "metrics"
        folder.mkdir(exist_ok=True)
        path = folder / ("__".join(key)+".json")
        mask_hashes = {r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r in queries}
        identity = dict(fingerprint=heat.fingerprint(cfg), prediction_lock_sha=heat.sha256(root / "predictions" / "locked.json"), mask_hashes=mask_hashes)
        if path.exists():
            if heat.read_json(path)["identity"] != identity:
                raise ValueError("Existing evaluation differs; GT changed")
            continue
        decoded = [evaluation_truth(r, cfg["eval_size"]) for r in queries]
        truth = np.stack([v[0] for v in decoded])
        labels = np.asarray([bool(r["mask_path"]) for r in queries])
        points, cases = [], {r["id"]: {} for r in queries}
        for method in METHODS:
            name = method["id"]
            values = []
            for row in queries:
                relative = f"predictions/{row['id']}.npz"
                maps = read_prediction(root / relative, cfg, expected_sha=lock["files"][relative])
                values.append(maps[name])
            maps = np.stack(values)
            point = corrected_metrics(truth, maps, labels, thresholds[name]["pixel"])
            diagnosed = []
            for row, value, mask, label in zip(queries, maps, truth, labels):
                case = image_diagnosis(value, mask, bool(label), thresholds[name]["image"], thresholds[name]["pixel"])
                cases[row["id"]][name] = case
                diagnosed.append(case)
            counts = {label: sum(v["outcome"] == label for v in diagnosed) for label in ("TP", "TN", "FP", "FN")}
            normal, abnormal = int((~labels).sum()), int(labels.sum())
            dices = [c["dice"] for c in diagnosed if c["dice"] is not None]
            legacy_threshold = (cfg["baseline_pixel_thresholds"][name.removeprefix("v1_")]
                                if name.startswith("v1_") else thresholds[name]["pixel"])
            legacy_detected = maps.reshape(len(maps), -1).max(1) >= legacy_threshold
            point.update(dataset=key[0], category=key[1], method=name, **counts,
                normal_images=normal, abnormal_images=abnormal, images=len(queries),
                image_FPR=counts["FP"]/normal if normal else None,
                image_recall=counts["TP"]/abnormal if abnormal else None,
                mean_dice=float(np.mean(dices)) if dices else None,
                empty_masks=sum(c["empty_anomaly_mask"] for c in diagnosed),
                legacy_pixel_threshold_FP=int((legacy_detected & ~labels).sum()),
                legacy_image_threshold=legacy_threshold,
                image_threshold=thresholds[name]["image"], pixel_threshold=thresholds[name]["pixel"],
                annotation_kind="bounding_box" if key[0] == "ld" else "as_provided_mask")
            points.append(point)
        immutable(path, dict(identity=identity, metrics=points, cases=cases, mask_audit=[v[1] for v in decoded]))
        print(f"Evaluated {key}: full cohort={len(queries)}; independent image/pixel thresholds", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=("prepare", "calibrate", "predict", "lock", "evaluate", "report"))
    p.add_argument("--base-work-dir", type=Path, default=Path("checkpoint/residual_hr_text_four_datasets_v1"))
    p.add_argument("--work-dir", type=Path, default=Path("checkpoint/patchcore_hr_comparison_v1"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--until-epoch", type=int)
    p.add_argument("--normal-count", type=int, default=32)
    p.add_argument("--memory-seed", type=int, default=42)
    p.add_argument("--bank-budget", type=int, default=4096)
    p.add_argument("--candidate-limit", type=int, default=8192)
    p.add_argument("--projection-dim", type=int, default=64)
    p.add_argument("--query-chunk", type=int, default=128)
    p.add_argument("--bank-chunk", type=int, default=4096)
    p.add_argument("--image-fpr", type=float, default=.05)
    p.add_argument("--pixel-fpr", type=float, default=.01)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-roots", default="{}")
    p.add_argument("--sample-fraction", type=float, default=.1)
    p.add_argument("--max-side", type=int, default=512)
    return p


def main():
    args = parser().parse_args()
    if args.stage == "report":
        from build_patchcore_hr_report import build_report
        build_report(args)
    elif args.stage == "lock":
        lock_predictions(args)
    else:
        globals()[args.stage](args)


if __name__ == "__main__":
    main()
