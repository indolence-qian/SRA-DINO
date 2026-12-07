#!/usr/bin/env python3
"""New 32-normal-image Coreset run: exact signed residuals and a newly trained T3."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn.functional import normalize

import full_memory_residual_experiment as base
import render_four_dataset_heatmaps as heat
from tools.coreset32_residual import add_candidates, bank_name, candidate_plan, finish_bank, residual_views
from tools.patchcore_hr import budget_sizes, stable_seed
from tools.residual_text_runtime import make_record

PROTOCOL = "coreset32_exact_residual_fresh_t3_v1"
METHODS = dict(four_hr="原 4 张 · 同预算 Coreset · 距离",
               full_hr="最多 32 张 · Coreset · 距离",
               dual_hr="最多 32 张 · Coreset · 距离＋重训 T3",
               dual_global="同一 Coreset · 距离＋重训 T3 · 仅整图读出")
CODE = (*base.CODE, "coreset32_residual_experiment.py", "tools/coreset32_residual.py")


def entries(dataset, category, kind, roots, size):
    from Datasets import DATASET_REGISTRY

    cls, splits, default = DATASET_REGISTRY[dataset]
    return cls(source=roots.get(dataset, default), classname=category, split=getattr(splits, kind),
               resize=size, imagesize=size).data_to_iterate


def fresh_queries(cfg):
    from Datasets import DATASET_CLASSES

    rows = []
    visa = sorted(DATASET_CLASSES["visa"], key=lambda c: heat.fingerprint([cfg["seed"], c]))
    val = set(visa[:max(1, round(len(visa) * .25))])
    for dataset in ("visa", *heat.TARGETS):
        for category in sorted(DATASET_CLASSES[dataset]):
            split = ("val" if category in val else "train") if dataset == "visa" else "eval"
            for _, _, image, mask in entries(dataset, category, "TEST", cfg["data_roots"], cfg["image_size"]):
                if mask and not Path(mask).is_file():
                    raise FileNotFoundError(f"Missing annotation: {mask}")
                rows.append(make_record(dataset, category, image, mask, split))
            print(f"Catalog test/source queries: {dataset}/{category}", flush=True)
    normals = base.grouped(r for r in rows if r["partition"] == "train" and not r["mask_path"])
    ordered = [sorted(items, key=lambda r: heat.fingerprint([cfg["seed"], "cal", r["id"]]))[:-1]
               for items in normals.values()]
    if not ordered or any(not items for items in ordered):
        raise ValueError("Need at least two normal source queries per TRAIN category")
    calibration = [g[i]["id"] for i in range(max(map(len, ordered))) for g in ordered if i < len(g)][:64]
    return rows, calibration


def pick_references(cfg, rows, historical):
    queried = {r["rgb_sha"] for r in rows}
    owners, result = {}, {}
    for dataset, category in base.grouped(rows):
        key = dataset, category
        paths = {os.path.abspath(image) for _, state, image, mask in
                 entries(*key, "TRAIN", cfg["data_roots"], cfg["image_size"])
                 if not mask and str(state).lower() in ("normal", "good", "ok")}
        chosen, seen = [], set()
        if historical is not None:
            original = historical.get(key, [])
            if len(original) != 4:
                raise ValueError(f"Expected the exact original four references: {key}")
            for old in original:
                path = os.path.abspath(old["image_path"])
                if path not in paths:
                    raise ValueError(f"Original reference no longer in normal TRAIN: {path}; use matching roots or COHORT_DIR=''")
                paths.remove(path)
                ref = make_record(*key, path, None, "reference")
                sha = ref["rgb_sha"]
                if sha != old["rgb_sha"] or sha in queried or sha in seen or owners.get(sha, key) != key:
                    raise ValueError(f"Original reference changed or overlaps queries/classes: {path}")
                chosen.append(ref)
                seen.add(sha)
                owners[sha] = key
        for path in sorted(paths, key=lambda p: (stable_seed(cfg["seed"], key, p), p)):
            if len(chosen) == cfg["normal_count"]:
                break
            ref = make_record(*key, path, None, "reference")
            sha = ref["rgb_sha"]
            if sha in queried or sha in seen or owners.get(sha, key) != key:
                continue
            chosen.append(ref)
            seen.add(sha)
            owners[sha] = key
        if len(chosen) < 4:
            raise ValueError(f"Need four eligible normal TRAIN images for the paired control: {key}")
        result["__".join(key)] = chosen
        print(f"Coreset normal references {key}: {len(chosen)}/{cfg['normal_count']} eligible images", flush=True)
    return result


def prepare(args):
    root, cohort = args.work_dir, args.cohort_dir
    base.input_paths(root, cohort)
    layers = [int(v) for v in args.layers.split(",")]
    if (not layers or min(layers) < 0 or len(set(layers)) != len(layers) or args.patch_size < 1
            or min(args.image_size, args.eval_size) < 32 or args.image_size % args.patch_size
            or not 1 <= args.feature_dim <= args.input_dim or not 4 <= args.normal_count <= 32
            or not 2 <= args.bank_budget <= args.candidate_limit or not .5 < args.tile_fraction < 1
            or not 0 < args.high_weight < 1 or not 0 < args.image_fpr < 1 or not 0 < args.pixel_fpr < 1
            or not math.isfinite(args.lr) or args.lr <= 0
            or min(args.shards, args.epochs, args.batch_size, args.selection_size, args.hidden,
                   args.query_chunk, args.bank_chunk, args.projection_dim) < 1):
        raise ValueError("Invalid Coreset / residual experiment settings")
    roots = json.loads(args.data_roots)
    if not isinstance(roots, dict) or set(roots) - {"visa", *heat.TARGETS}:
        raise ValueError("DATA_ROOTS_JSON must map supported dataset names to roots")
    cfg = {key: getattr(args, key) for key in ("epochs", "batch_size", "lr", "shards", "image_size", "patch_size",
           "input_dim", "feature_dim", "hidden", "eval_size", "selection_size", "dino_model_name", "precision", "seed",
           "tile_fraction", "high_weight", "query_chunk", "bank_chunk", "image_fpr", "pixel_fpr", "normal_count",
           "bank_budget", "candidate_limit", "projection_dim")}
    prompt_path = base.REPO / "configs" / "text_ablation_prompts_v1.json"
    prompts = base.validate_prompts(heat.read_json(prompt_path))
    if len(prompts) != 24:
        raise ValueError("Expected the paired 24-direction T3 specification")
    paths = {k: str(getattr(args, k)) for k in ("dino_repo_dir", "dino_weights", "clip_weights")}
    cfg.update(protocol=PROTOCOL, layers=layers, data_seed=args.seed, data_roots=roots, prompts=prompts,
               cohort_path=str(cohort) if cohort else None, torch_version=str(torch.__version__),
               numpy_version=np.__version__, code=base.code_hashes(), **paths)
    if (root / "config.json").is_file():
        saved, _ = base.cfg_and_rows(root)
        if any(saved[name] != value for name, value in cfg.items()):
            raise ValueError("Inputs/settings changed; use a new WORK_DIR")
        print("Reusing this Coreset run's manifest and references", flush=True)
        return
    if not (args.dino_repo_dir / "hubconf.py").is_file():
        raise FileNotFoundError("DINO_REPO_DIR must contain hubconf.py")
    cfg.update(dino_sha=heat.sha256(args.dino_weights), clip_sha=heat.sha256(args.clip_weights),
               backbone_code=base.backbone_hash(args.dino_repo_dir))
    if cohort:
        old = heat.read_json(cohort / "config.json")
        provenance = {name: heat.sha256(cohort / name) for name in ("config.json", "manifest.json", "references.json")}
        if (old["protocol"] != heat.PROTOCOL or old["manifest_sha"] != provenance["manifest.json"]
                or old["references_sha"] != provenance["references.json"]):
            raise ValueError("Expected the verified original four-dataset cohort")
        fixed = ("layers", "dino_sha", "dino_model_name", "image_size", "patch_size", "input_dim",
                 "eval_size", "tile_fraction", "high_weight", "precision")
        if any(old[name] != cfg[name] for name in fixed):
            raise ValueError("Match the original geometry/encoder settings or use COHORT_DIR=''")
        rows, calibration = heat.read_json(cohort / "manifest.json"), old["calibration_ids"]
        historical = base.grouped(heat.read_json(cohort / "references.json"))
    else:
        provenance, historical = None, None
        rows, calibration = fresh_queries(cfg)
    base.validate_rows(rows, calibration)
    refs = pick_references(cfg, rows, historical)
    patches = (args.image_size // args.patch_size) ** 2
    bank_bytes = sum(sum(budget_sizes(args.bank_budget, n * patches, n * 4 * patches))
                     for r in refs.values() for n in (4, len(r))) * len(layers) * (args.input_dim * 2 + 8)
    source_bytes = sum(r["partition"] != "eval" for r in rows) * 5 * len(layers) * patches * (2 * args.feature_dim + 8)
    target_bytes = sum(r["partition"] == "eval" for r in rows) * len(METHODS) * 4 * args.eval_size**2
    need = math.ceil(1.05 * (bank_bytes + source_bytes + target_bytes))
    root.mkdir(parents=True, exist_ok=True)
    print(f"Estimated disk: bank {bank_bytes/2**30:.2f} GiB, all artifacts about {need/2**30:.1f} GiB", flush=True)
    if shutil.disk_usage(root).free < need:
        raise OSError(f"Need about {need/2**30:.1f} GiB free for the new experiment")
    base.immutable(root / "manifest.json", rows)
    base.immutable(root / "references.json", refs)
    cfg.update(cohort=provenance, calibration_ids=calibration, manifest_sha=heat.sha256(root / "manifest.json"),
               references_sha=heat.sha256(root / "references.json"))
    base.immutable(root / "config.json", cfg)


def bank_for(root, cfg, key, refs, extractor):
    folder = root / "banks" / "__".join(key)
    index, path = folder / "index.json", folder / "coreset.npz"
    identity = dict(config=heat.fingerprint(cfg), references=[r["id"] for r in refs])
    patches = (cfg["image_size"] // cfg["patch_size"]) ** 2
    if not index.exists():
        plan = candidate_plan(cfg, len(refs), key)
        expected = (5, len(cfg["layers"]), patches, cfg["input_dim"])
        for n, row in enumerate(refs):
            views, _ = base.query_views(extractor, row)
            if tuple(views.shape) != expected or not torch.isfinite(views).all():
                raise ValueError(f"Invalid normal features: {row['id']}")
            add_candidates(plan, n, views.to(torch.float16).cpu().numpy())
            if n == 0 or (n + 1) % 8 == 0 or n + 1 == len(refs):
                print(f"Bank {key}: encoded {n + 1}/{len(refs)} normal images", flush=True)
        print(f"Bank {key}: selecting Coreset patches", flush=True)
        arrays, audit = finish_bank(plan, cfg, key, extractor.device)
        base.atomic_npz(path, **arrays)
        base.immutable(index, dict(identity=identity, bank_sha=heat.sha256(path), selection=audit))
        del arrays, plan
    saved = heat.read_json(index)
    if saved["identity"] != identity:
        raise ValueError(f"Stale Coreset bank {key}")
    raw = base.artifact_read(path, saved["bank_sha"])
    output = {}
    for arm, images in (("core", len(refs)), ("four", 4)):
        budget = budget_sizes(cfg["bank_budget"], images * patches, images * 4 * patches)
        for layer in range(len(cfg["layers"])):
            for scale, count in zip(("global", "local"), budget):
                name = bank_name(arm, layer, scale)
                matrix = raw[name]
                if matrix.shape != (count, cfg["input_dim"]) or matrix.dtype != np.float16 or not np.isfinite(matrix).all():
                    raise ValueError(f"Invalid Coreset matrix: {key}/{name}")
                output[name] = normalize(torch.from_numpy(matrix).to(extractor.device, torch.float32), dim=-1)
    print(f"Bank {key}: {sum(len(v) for k, v in output.items() if k.startswith('core_'))} main vectors resident", flush=True)
    return output


@contextmanager
def runtime():
    overrides = dict(PROTOCOL=PROTOCOL, METHODS=METHODS, CODE=CODE, bank_for=bank_for, residual_views=residual_views)
    previous = {key: getattr(base, key) for key in overrides}
    try:
        for key, value in overrides.items():
            setattr(base, key, value)
        yield
    finally:
        for key, value in previous.items():
            setattr(base, key, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "prepare", "t3-status", "export", "train", "predict", "lock", "evaluate", "report"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--cohort-dir", type=Path)
    parser.add_argument("--data-roots", default="{}")
    parser.add_argument("--dino-repo-dir", type=Path, default=Path("dinov3"))
    parser.add_argument("--dino-weights", type=Path, default=Path("dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"))
    parser.add_argument("--clip-weights", type=Path, default=Path("CLIP/ckpt/ViT-L-14-336px.pt"))
    parser.add_argument("--dino-model-name", default="dinov3_vitl16")
    parser.add_argument("--layers", default="5,11,17,23")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device", default="cuda:0")
    for name, default in (("shards", 1), ("shard", 0), ("seed", 42), ("epochs", 15), ("batch-size", 4),
                          ("image-size", 512), ("patch-size", 16), ("input-dim", 1024), ("feature-dim", 256),
                          ("hidden", 256), ("eval-size", 512), ("selection-size", 128), ("query-chunk", 1024),
                          ("bank-chunk", 4096), ("normal-count", 32), ("bank-budget", 4096),
                          ("candidate-limit", 8192), ("projection-dim", 64)):
        parser.add_argument("--" + name, type=int, default=default)
    for name, default in (("image-fpr", .05), ("pixel-fpr", .01), ("high-weight", .25),
                          ("tile-fraction", .6), ("lr", .0001), ("sample-fraction", .1)):
        parser.add_argument("--" + name, type=float, default=default)
    args = parser.parse_args()
    for key in ("work_dir", "cohort_dir", "dino_repo_dir", "dino_weights", "clip_weights"):
        path = getattr(args, key)
        if path is not None:
            setattr(args, key, path.resolve())
    root = args.work_dir
    with runtime():
        if args.stage == "preflight":
            base.input_paths(root, args.cohort_dir)
        elif args.stage == "prepare":
            prepare(args)
        elif args.stage == "t3-status":
            cfg, _ = base.cfg_and_rows(root)
            if (root / "decision.json").is_file():
                base.selection(root, cfg)
                print("sealed")
            else:
                print("train")
        elif args.stage in ("export", "predict"):
            base.run_features(root, args.shard, torch.device(args.device),
                              "source" if args.stage == "export" else "predictions")
        elif args.stage == "train":
            base.train(root, torch.device(args.device))
        elif args.stage == "lock":
            cfg, rows = base.cfg_and_rows(root)
            base.selection(root, cfg)
            locked = base.lock_artifacts(root, cfg, rows, "predictions")
            print(f"Locked {len(locked['files'])} test predictions before GT evaluation", flush=True)
        elif args.stage == "evaluate":
            base.evaluate(root, args.shard)
        else:
            build_report(root, args.sample_fraction)


def build_report(root, fraction):
    from build_full_memory_residual_report import build_report as render

    cfg, _ = base.cfg_and_rows(root)
    return render(root, fraction, report_title="32 张正常图 Coreset 双残差基线",
                  archive_name="coreset32_residual_report.zip",
                  fresh_four_title="新选 4 张 · 同预算 Coreset · 距离",
                  report_experiment={k: cfg[k] for k in ("protocol", "normal_count", "bank_budget", "candidate_limit", "projection_dim")})


if __name__ == "__main__":
    main()
