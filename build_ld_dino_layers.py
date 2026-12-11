"""Export single-block DINO distance maps for the frozen LD comparison."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

import full_memory_residual_experiment as frozen
import render_four_dataset_heatmaps as heat
from tools.coreset32_residual import (add_candidates, bank_name, candidate_plan,
                                      finish_bank, nearest_delta)
from tools.residual_text import fuse_views
from tools.residual_text_runtime import FrozenDinoExtractor, atomic_npz


DISPLAY_MAX = 1.0
TEMPLATE = Path(__file__).resolve().parent / "asset" / "ld_dino_layers.html"


def official_bank(root, cfg, category, refs):
    folder = root / "banks" / f"ld__{heat.component(category)}"
    index = heat.read_json(folder / "index.json")
    if index["identity"] != dict(config=heat.fingerprint(cfg), references=[r["id"] for r in refs]):
        raise ValueError(f"Frozen normal bank identity differs for LD/{category}")
    return index["bank_sha"], folder / "coreset.npz"


def layer_banks(cfg, category, refs, cache, extractor, layers, bank_sha, bank_path):
    device = extractor.device
    archived = frozen.artifact_read(bank_path, bank_sha)
    official = {layer: i for i, layer in enumerate(cfg["layers"])}
    raw = {bank_name("core", layer, scale): archived[bank_name("core", official[layer], scale)]
           for layer in layers if layer in official for scale in ("global", "local")}
    del archived
    extra = set(layers) - official.keys()
    if extra:
        extra_path = cache / f"bank_{heat.component(category)}.npz"
        meta = extra_path.with_suffix(".json")
        if meta.is_file():
            new = frozen.artifact_read(extra_path, heat.read_json(meta)["sha"])
        else:
            plan_cfg = dict(cfg, layers=list(layers))
            plans = candidate_plan(plan_cfg, len(refs), ("ld", category))
            plans = {key: value for key, value in plans.items() if key[0] == "core" and layers[key[1]] in extra}
            for index, row in enumerate(refs):
                features, _ = frozen.query_views(extractor, row)
                add_candidates(plans, index, features.to(torch.float16).cpu().numpy())
            print(f"DINO layers LD/{category}: selecting {len(extra)} diagnostic layer banks", flush=True)
            arrays, _ = finish_bank(plans, plan_cfg, ("ld", category), device)
            new = {bank_name("core", layers[i], scale): arrays[bank_name("core", i, scale)]
                   for _, i, scale in plans}
            atomic_npz(extra_path, **new)
            frozen.immutable(meta, dict(sha=heat.sha256(extra_path)))
        raw.update(new)
    return {name: normalize(torch.from_numpy(values).to(device, torch.float32), dim=-1)
            for name, values in raw.items()}


@torch.inference_mode()
def patch_distances(views, layers, pools, cfg):
    side = cfg["image_size"] // cfg["patch_size"]
    expected = (5, len(layers), side * side, cfg["input_dim"])
    if tuple(views.shape) != expected or not torch.isfinite(views).all():
        raise ValueError(f"Expected finite five-view DINO features of shape {expected}")
    distances = torch.empty((5, len(layers), side, side), device=views.device, dtype=torch.float32)
    for i, layer in enumerate(layers):
        for scale, indices in (("global", [0]), ("local", [1, 2, 3, 4])):
            query = normalize(views[indices, i].reshape(-1, cfg["input_dim"]).float(), dim=-1)
            residual = nearest_delta(query, pools[bank_name("core", layer, scale)], cfg["query_chunk"], cfg["bank_chunk"])
            distances[indices, i] = residual.norm(dim=-1).reshape(len(indices), side, side)
    return distances.cpu().numpy()


def layer_predictions(root, cfg, work, rows, args, final_lock):
    refs_path = root / "references.json"
    if heat.sha256(refs_path) != cfg["references_sha"]:
        raise ValueError("Frozen normal reference manifest changed")
    refs = heat.read_json(refs_path)
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    bank_info = {category: official_bank(root, cfg, category, refs[f"ld__{category}"]) for category in groups}
    repo = Path(__file__).resolve().parent
    code = ("build_ld_dino_layers.py", "tools/coreset32_residual.py", "tools/residual_text_runtime.py",
            "tools/patchcore_hr.py", "tools/reference_highres.py", "full_memory_residual_experiment.py")
    identity = dict(final_lock=final_lock, reference_sha=cfg["references_sha"], scope=args.dino_layers,
                    tokens=args.export_dino_tokens, code={p: heat.sha256(repo / p) for p in code})
    cache = work / "dino_layers" / heat.fingerprint(identity)[:20]
    index = cache / "config.json"
    saved = heat.read_json(index) if index.is_file() else None
    extractor = None
    try:
        if saved is not None:
            if saved["identity"] != identity:
                raise ValueError("DINO layer cache identity differs")
            layers, depth = saved["layers"], saved["depth"]
        else:
            layers = depth = None
        for category, group in sorted(groups.items()):
            bank_sha, bank_path = bank_info[category]
            paths = {r["id"]: cache / "scores" / f"{heat.component(r['id'])}.npz" for r in group}
            pending = [r for r in group if not paths[r["id"]].with_suffix(".json").is_file()]
            item_identity = dict(run=identity, bank=bank_sha)
            if pending:
                if args.mode == "report":
                    raise FileNotFoundError("DINO layer scores are missing. Use run mode for frozen DINO inference.")
                if extractor is None:
                    if frozen.backbone_hash(args.dino_repo_dir) != cfg["backbone_code"]:
                        raise ValueError("DINO_REPO_DIR differs from the frozen final experiment")
                    if args.dino_layers == "all" and cfg["dino_model_name"] != "dinov3_vitl16":
                        raise ValueError("All-layer mode expects the original DINOv3 ViT-L/16 architecture")
                    layers = list(range(24)) if args.dino_layers == "all" else sorted(cfg["layers"])
                    runtime = dict(cfg, layers=layers, dino_repo_dir=str(args.dino_repo_dir),
                                   dino_weights=str(args.dino_weights))
                    extractor = FrozenDinoExtractor(runtime, torch.device(args.device))
                    depth = len(extractor.model.blocks)
                    if args.dino_layers == "all" and len(layers) != depth:
                        raise ValueError(f"Expected to capture all DINO blocks, found depth {depth}")
                    frozen.immutable(index, dict(identity=identity, layers=layers, depth=depth))
                pools = layer_banks(cfg, category, refs[f"ld__{category}"], cache, extractor,
                                    layers, bank_sha, bank_path)
                for count, row in enumerate(pending, 1):
                    features, pixel_boxes = frozen.query_views(extractor, row)
                    distances = patch_distances(features, layers, pools, cfg)
                    data = dict(layers=np.asarray(layers, np.int16), patch_distances=distances,
                                boxes=frozen.normalized_boxes(pixel_boxes, row["native_size"]))
                    if args.export_dino_tokens:
                        data["global_patch_tokens"] = features[0].to(torch.float16).cpu().numpy()
                    path = paths[row["id"]]
                    atomic_npz(path, **data)
                    frozen.immutable(path.with_suffix(".json"), dict(identity=item_identity, sha=heat.sha256(path)))
                    if count == 1 or count % 10 == 0 or count == len(pending):
                        print(f"DINO layer inference LD/{category}: {count}/{len(pending)}", flush=True)
                del pools
            for row in group:
                path = paths[row["id"]]
                meta = heat.read_json(path.with_suffix(".json"))
                if meta["identity"] != item_identity:
                    raise ValueError(f"Stale DINO layer scores: {path}")
        return layers, depth, cache
    finally:
        if extractor is not None:
            extractor.close()


def render_layers(stage, final_root, cfg, lock_sha, records, cases, args):
    layers, depth, cache = layer_predictions(final_root, cfg, args.work_dir, records, args, lock_sha)
    assets, results = set(), []
    largest_delta = 0.0
    official_indices = [layers.index(layer) for layer in cfg["layers"]]
    for case in cases:
        if not case["in_gallery"]:
            continue
        rid = heat.component(case["id"])
        relative = Path("dino_layers") / heat.component(case["category"]) / rid
        folder = stage / relative
        folder.mkdir(parents=True)
        path = cache / "scores" / f"{rid}.npz"
        meta = heat.read_json(path.with_suffix(".json"))
        data = frozen.artifact_read(path, meta["sha"])
        distances = torch.from_numpy(data["patch_distances"])[None]
        boxes = torch.from_numpy(data["boxes"])[None]
        grid = cfg["image_size"] // cfg["patch_size"]
        if (data["layers"].tolist() != layers or tuple(distances.shape) != (1, 5, len(layers), grid, grid)
                or tuple(boxes.shape) != (1, 5, 4) or not torch.isfinite(distances).all()):
            raise ValueError(f"Invalid DINO score maps: {rid}")
        maps = fuse_views(distances, boxes, cfg["eval_size"], True, cfg["high_weight"])[0].numpy()
        # Reconstruct the original visual path in its original reduction order.
        official_distance = distances[:, :, official_indices].mean(2, keepdim=True)
        reconstructed = fuse_views(official_distance, boxes, cfg["eval_size"], True, cfg["high_weight"])[0, 0].numpy()
        with np.load(final_root / "predictions" / f"{rid}.npz", allow_pickle=False) as sealed:
            difference = float(np.max(np.abs(reconstructed - sealed["full_hr"])))
        largest_delta = max(largest_delta, difference)
        # A fixed, shared scale avoids independent contrast stretching across layers.
        shared = case["files"]["four_hr"]
        with Image.open(stage / shared["original"]) as src:
            original = src.convert("RGB")
        images = []
        for layer, values in zip(layers, maps):
            heatmap = Image.fromarray(heat.jet(values / DISPLAY_MAX)).resize(original.size, Image.Resampling.BILINEAR)
            prefix = f"block_{layer + 1:02d}"
            files = {"heatmap": folder / f"{prefix}.png", "overlay": folder / f"{prefix}_overlay.jpg"}
            heatmap.save(files["heatmap"])
            Image.blend(original, heatmap, .45).save(files["overlay"])
            assets.update(files.values())
            images.append(dict(block=layer + 1, **{key: file.relative_to(stage).as_posix() for key, file in files.items()}))
        score_file = folder / "layer_patch_scores.npz"
        score_data = {key: value for key, value in data.items() if key != "global_patch_tokens"}
        atomic_npz(score_file, **score_data)
        assets.add(score_file)
        features = None
        if args.export_dino_tokens:
            features = folder / "layer_patch_tokens.npz"
            atomic_npz(features, layers=data["layers"], global_patch_tokens=data["global_patch_tokens"])
            assets.add(features)
        results.append(dict(id=rid, dataset=case["dataset"], category=case["category"], label=case["label"],
                            filename=case["filename"], original=shared["original"], gt=shared["gt"],
                            scores=score_file.relative_to(stage).as_posix(),
                            tokens=features.relative_to(stage).as_posix() if features else None, maps=images))
    payload = dict(cases=results, images=len(cases), block_count=depth, blocks=[layer + 1 for layer in layers],
                   official_blocks=[layer + 1 for layer in cfg["layers"]], display_max=DISPLAY_MAX,
                   local_weight=cfg["high_weight"], raw_tokens=args.export_dino_tokens,
                   max_visual_reconstruction_delta=largest_delta)
    heat.write_json(stage / "dino_layer_analysis.json", payload)
    template = TEMPLATE.read_text(encoding="utf-8")
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    page = stage / "dino_layers.html"
    page.write_text(template.replace("__LAYER_DATA__", encoded), encoding="utf-8")
    print(f"DINO layer maps: {len(layers)} blocks × {len(results)} images; maximum visual-score difference {largest_delta:.6g}",
          flush=True)
    return assets | {page, stage / "dino_layer_analysis.json"}
