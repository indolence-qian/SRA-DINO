#!/usr/bin/env python3
"""Full normal memory, exact visual residuals, and a fresh T3 head (no Flow)."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch

import render_four_dataset_heatmaps as heat
import residual_text_experiment as scores
from patchcore_hr_experiment import grouped, immutable, normal_catalog
from tools.full_memory_residual import pool_path, residual_views
from tools.patchcore_hr import image_diagnosis
from tools.residual_text import fuse_views, positive_text_fusion, text_loss
from tools.residual_text_runtime import (FrozenDinoExtractor, atomic_npz, encode_text_bank, normalized_boxes,
                                         read_torch, save_torch, source_labels, unchanged)
from tools.text_ablation import MODES, TextMatcher, corrected_metrics, evaluation_truth, validate_prompts

REPO = Path(__file__).resolve().parent
PROTOCOL = "full_normal_memory_dual_residual_no_flow_v1"
METHODS = {
    "four_hr": "原 4 张参考 · 最近邻距离 · 五视图",
    "full_hr": "全量库 · 最近邻距离 · 五视图",
    "dual_hr": "全量库 · 距离＋重训 T3 · 五视图",
    "dual_global": "全量库 · 距离＋重训 T3 · 仅整图读出",
}
CODE = ("full_memory_residual_experiment.py", "tools/full_memory_residual.py", "tools/residual_text.py",
        "tools/residual_text_runtime.py", "tools/reference_highres.py", "tools/text_ablation.py",
        "residual_text_experiment.py", "tools/patchcore_hr.py", "tools/vlm_next_diagnostics.py",
        "patchcore_hr_experiment.py", "train_test_four_datasets.py", "Datasets/__init__.py", "Datasets/ld.py")


def input_paths(root, cohort):
    if cohort and (root == cohort or root in cohort.parents or cohort in root.parents):
        raise ValueError("WORK_DIR must be separate from the existing COHORT_DIR")
    path = root / "config.json"
    if path.exists() and heat.read_json(path)["protocol"] != PROTOCOL:
        raise ValueError("WORK_DIR belongs to another experiment")
    if not path.exists() and root.exists():
        allowed = {"run.log", ".run.lock", "manifest.json", "references.json"}
        if any(p.name not in allowed for p in root.iterdir()):
            raise ValueError("Use a new or already initialized WORK_DIR")


def code_hashes():
    return {name: heat.sha256(REPO / name) for name in CODE}


def backbone_hash(path):
    return heat.fingerprint({p.relative_to(path).as_posix(): heat.sha256(p) for p in sorted(path.rglob("*.py"))})


def cfg_and_rows(root):
    cfg = heat.read_json(root / "config.json")
    if cfg["protocol"] != PROTOCOL or cfg["code"] != code_hashes():
        raise ValueError("Experiment protocol or prediction code changed; use a new WORK_DIR")
    for name in ("manifest", "references"):
        if heat.sha256(root / f"{name}.json") != cfg[name + "_sha"]:
            raise ValueError(f"Experiment {name} changed")
    return cfg, heat.read_json(root / "manifest.json")


def fresh_catalog(args):
    from train_test_four_datasets import catalog

    records, candidates = catalog(argparse.Namespace(source="visa", source_root="", target_root="",
        eval_datasets=",".join(heat.TARGETS), data_roots=args.data_roots, image_size=args.image_size,
        data_seed=args.seed, limit_per_category=0))
    visa = sorted({r["category"] for r in records if r["dataset"] == "visa"},
                  key=lambda category: heat.fingerprint([args.seed, category]))
    if len(visa) < 2:
        raise ValueError("At least two VisA classes are needed for source-only selection")
    validation = set(visa[:max(1, round(len(visa)*.25))])
    for row in records:
        if row["dataset"] == "visa":
            row["partition"] = "val" if row["category"] in validation else "train"
    normals = grouped(r for r in records if r["partition"] == "train" and not r["mask_path"])
    ordered = [sorted(g, key=lambda r: heat.fingerprint([args.seed, "cal", r["id"]]))[:-1] for g in normals.values()]
    if not ordered or any(not g for g in ordered):
        raise ValueError("Need at least two source TRAIN normal queries per category for disjoint CAL")
    calibration = [g[i]["id"] for i in range(max(map(len, ordered))) for g in ordered if i < len(g)][:64]
    return records, candidates, calibration


def validate_rows(rows, calibration):
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)) or not calibration or len(set(calibration)) != len(calibration):
        raise ValueError("Duplicate query IDs or invalid source calibration IDs")
    seen = {}
    for row in rows:
        for field in ("dataset", "category", "id"):
            heat.component(row[field])
        part = row["partition"]
        if part not in ("train", "val", "eval") or (part != "eval") != (row["dataset"] == "visa"):
            raise ValueError("Only VisA source data may enter training or selection")
        if seen.setdefault(row["rgb_sha"], part) != part:
            raise ValueError("Image content overlaps data partitions")
    if {r["dataset"] for r in rows if r["partition"] == "eval"} != set(heat.TARGETS):
        raise ValueError("Expected MVTec, BTAD, MPDD and LD test data")
    train, val, cal = source_parts(rows, calibration)
    if (len(cal) != len(calibration) or any(r["mask_path"] for r in cal)
            or {r["rgb_sha"] for r in cal} & {r["rgb_sha"] for r in train}):
        raise ValueError("Expected a disjoint, normal VisA CAL split")
    if any({bool(r["mask_path"]) for r in split} != {True, False} for split in (train, val)):
        raise ValueError("Source TRAIN and VAL need both normal and anomalous images")
    if {r["category"] for r in train} & {r["category"] for r in val}:
        raise ValueError("Source validation categories must be held out")


def source_parts(rows, calibration):
    ids = set(calibration)
    return ([r for r in rows if r["partition"] == "train" and r["id"] not in ids],
            [r for r in rows if r["partition"] == "val"],
            [r for r in rows if r["partition"] == "train" and r["id"] in ids])


def choose_references(rows, candidates, old_references, seed):
    blocked = {r["rgb_sha"] for r in rows}
    references = {}
    by_category = grouped(candidates)
    for key in grouped(rows):
        chosen = []
        by_sha = {}
        for row in sorted(by_category.get(key, []), key=lambda r: r["id"]):
            if row["partition"] != "reference" or row["mask_path"]:
                raise ValueError(f"Normal TRAIN candidates required: {key}")
            if row["rgb_sha"] not in blocked:
                by_sha.setdefault(row["rgb_sha"], row)
        if old_references is not None:
            old = old_references.get(key, [])
            if len(old) != 4 or len({r["rgb_sha"] for r in old}) != 4:
                raise ValueError(f"Expected exactly four original references: {key}")
            for ref in old:
                picked = by_sha.pop(ref["rgb_sha"], None)
                if picked is None:
                    raise ValueError(f"Historical reference missing from eligible normal TRAIN content: {key}")
                chosen.append(picked)
        chosen.extend(sorted(by_sha.values(), key=lambda r: heat.fingerprint([seed, "reference", r["rgb_sha"]])))
        if len(chosen) < 4:
            raise ValueError(f"Need at least four unique normal TRAIN images for the nested control: {key}")
        references["__".join(key)] = chosen
        print(f"Normal bank {key}: all {len(chosen)} eligible images", flush=True)
    return references


def prepare(args):
    root, cohort = args.work_dir, args.cohort_dir
    input_paths(root, cohort)
    layers = [int(i) for i in args.layers.split(",")]
    if (not layers or min(layers) < 0 or len(layers) != len(set(layers)) or args.patch_size < 1
            or args.image_size < 32 or args.image_size % args.patch_size
            or not 0 < args.feature_dim <= args.input_dim or not .5 < args.tile_fraction < 1
            or not 0 < args.high_weight < 1 or not 0 < args.image_fpr < 1 or not 0 < args.pixel_fpr < 1
            or not math.isfinite(args.lr) or args.lr <= 0 or min(args.shards, args.epochs, args.batch_size,
                args.query_chunk, args.bank_chunk, args.eval_size, args.selection_size, args.hidden) < 1):
        raise ValueError("Invalid experiment settings")
    roots = json.loads(args.data_roots)
    if not isinstance(roots, dict) or set(roots) - {"visa", *heat.TARGETS}:
        raise ValueError("DATA_ROOTS_JSON must map supported dataset names to data roots")
    if not (args.dino_repo_dir / "hubconf.py").is_file():
        raise FileNotFoundError("DINO_REPO_DIR must contain hubconf.py")
    cfg = {key: getattr(args, key) for key in ("epochs", "batch_size", "lr", "shards", "image_size", "patch_size",
        "input_dim", "feature_dim", "hidden", "eval_size", "selection_size", "dino_model_name", "precision", "seed",
        "tile_fraction", "high_weight", "query_chunk", "bank_chunk", "image_fpr", "pixel_fpr")}
    prompt_file = REPO / "configs" / "text_ablation_prompts_v1.json"
    prompts = validate_prompts(heat.read_json(prompt_file))
    if len(prompts) != 24:
        raise ValueError("Expected the 24-pair T3 prompt specification")
    cfg.update(protocol=PROTOCOL, layers=layers, data_seed=args.seed, data_roots=roots,
               dino_repo_dir=str(args.dino_repo_dir), dino_weights=str(args.dino_weights),
               clip_weights=str(args.clip_weights), dino_sha=heat.sha256(args.dino_weights),
               clip_sha=heat.sha256(args.clip_weights), backbone_code=backbone_hash(args.dino_repo_dir),
               code=code_hashes(), torch_version=str(torch.__version__), prompts=prompts,
               cohort={key: heat.sha256(cohort / key) for key in ("config.json", "manifest.json", "references.json")}
               if cohort is not None else None)
    if (root / "config.json").exists():
        saved, _ = cfg_and_rows(root)
        if any(saved[name] != value for name, value in cfg.items()):
            raise ValueError("Inputs or settings changed; use a new WORK_DIR")
        return
    if cohort is not None:
        old = heat.read_json(cohort / "config.json")
        if (old["protocol"] != heat.PROTOCOL or old["manifest_sha"] != cfg["cohort"]["manifest.json"]
                or old["references_sha"] != cfg["cohort"]["references.json"]):
            raise ValueError("Expected the verified original four-dataset cohort and references")
        fixed_geometry = ("layers", "dino_sha", "dino_model_name", "image_size", "patch_size", "input_dim",
                          "eval_size", "tile_fraction", "high_weight", "precision")
        if any(old[name] != cfg[name] for name in fixed_geometry):
            raise ValueError("Match the original geometry/encoder settings for the historical four-reference control")
        rows = heat.read_json(cohort / "manifest.json")
        original_refs = grouped(heat.read_json(cohort / "references.json"))
        calibration = old["calibration_ids"]
        validate_rows(rows, calibration)
        candidates = normal_catalog(cfg, grouped(rows), roots)
    else:
        rows, candidates, calibration = fresh_catalog(args)
        original_refs = None
        validate_rows(rows, calibration)
    refs = choose_references(rows, candidates, original_refs, args.seed)
    patches = (args.image_size // args.patch_size) ** 2
    bank_bytes = sum(map(len, refs.values())) * 5 * len(layers) * patches * args.input_dim * 2
    source_bytes = sum(r["partition"] != "eval" for r in rows) * 5 * len(layers) * patches * (args.feature_dim*2 + 8)
    target_bytes = sum(r["partition"] == "eval" for r in rows) * len(METHODS) * args.eval_size**2 * 4
    need = math.ceil((bank_bytes + source_bytes + target_bytes) * 1.05)
    print(f"Estimated banks + source features + maps: {need/2**30:.1f} GiB with 5% headroom", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < need:
        raise OSError(f"Full bank requires about {need/2**30:.1f} GiB free in WORK_DIR; select a larger disk")
    immutable(root / "manifest.json", rows)
    immutable(root / "references.json", refs)
    cfg.update(calibration_ids=calibration, references_sha=heat.sha256(root / "references.json"),
               manifest_sha=heat.sha256(root / "manifest.json"))
    immutable(root / "config.json", cfg)


def query_views(extractor, row):
    unchanged(row)
    with Image.open(row["image_path"]) as image:
        features, boxes = extractor.views(image.convert("RGB"))
    return torch.stack(features), boxes


def bank_for(root, cfg, key, refs, extractor):
    folder = root / "banks" / "__".join(key)
    metadata = folder / "index.json"
    identity = dict(config=heat.fingerprint(cfg), references=[r["id"] for r in refs])
    patches = (cfg["image_size"] // cfg["patch_size"]) ** 2
    specs = {(i, s): k*patches for i in range(len(cfg["layers"])) for s, k in (("global", 1), ("local", 4))}
    if not metadata.exists():
        folder.mkdir(parents=True, exist_ok=True)
        temp = {key: pool_path(folder, *key).with_suffix(".partial.npy") for key in specs}
        arrays = {key: np.lib.format.open_memmap(temp[key], mode="w+", dtype=np.float16,
                  shape=(len(refs)*count, cfg["input_dim"])) for key, count in specs.items()}
        for index, row in enumerate(refs):
            features, _ = query_views(extractor, row)
            if tuple(features.shape) != (5, len(cfg["layers"]), patches, cfg["input_dim"]) or not torch.isfinite(features).all():
                raise ValueError(f"Invalid normal feature geometry: {row['id']}")
            values = features.to(torch.float16).cpu().numpy()
            for (layer, scale), count in specs.items():
                selected = values[:1, layer] if scale == "global" else values[1:, layer]
                arrays[layer, scale][index*count:(index+1)*count] = selected.reshape(count, -1)
            if (index + 1) % 25 == 0 or index + 1 == len(refs):
                print(f"Bank {key}: {index+1}/{len(refs)} normal images encoded", flush=True)
        for bank_key in specs:
            arrays[bank_key].flush()
            del arrays[bank_key]
            temp[bank_key].replace(pool_path(folder, *bank_key))
        files = {pool_path(folder, *k).name: heat.sha256(pool_path(folder, *k)) for k in specs}
        immutable(metadata, dict(identity=identity, files=files))
    saved = heat.read_json(metadata)
    if saved["identity"] != identity:
        raise ValueError(f"Stale bank for {key}")
    pools = {}
    for bank_key, count in specs.items():
        path = pool_path(folder, *bank_key)
        if heat.sha256(path) != saved["files"][path.name]:
            raise ValueError(f"Bank changed: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (len(refs)*count, cfg["input_dim"]) or array.dtype != np.float16:
            raise ValueError(f"Invalid bank array: {path}")
        pools[bank_key] = array
    return pools


def artifact_path(root, row, stage):
    return root / stage / (row["id"] + ".npz")


def artifact_read(path, expected):
    if heat.sha256(path) != expected:
        raise ValueError(f"Changed artifact: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def published(path, identity):
    metadata = path.with_suffix(".json")
    if not metadata.exists():
        return False
    saved = heat.read_json(metadata)
    if saved["identity"] != identity or heat.sha256(path) != saved["sha"]:
        raise ValueError(f"Stale artifact: {path}")
    return True


def run_features(root, shard, device, stage):
    cfg, rows = cfg_and_rows(root)
    if not 0 <= shard < cfg["shards"]:
        raise ValueError("Invalid shard")
    target = stage == "predictions"
    groups = grouped(r for r in rows if (r["partition"] == "eval") == target)
    sources = heat.read_json(root / "references.json")
    model, decision = load_selected(root, cfg, device) if target else (None, None)
    identity = dict(config=heat.fingerprint(cfg), decision=heat.sha256(root / "decision.json") if target else None)
    extractor = None
    try:
        for index, (key, group) in enumerate(groups.items()):
            if index % cfg["shards"] != shard:
                continue
            pending = [row for row in group if not published(artifact_path(root, row, stage), identity)]
            if not pending:
                continue
            if (root / (stage + "_lock.json")).exists():
                raise ValueError(f"Cannot replace sealed {stage}")
            if extractor is None:
                if backbone_hash(Path(cfg["dino_repo_dir"])) != cfg["backbone_code"]:
                    raise ValueError("Frozen DINO implementation changed")
                extractor = FrozenDinoExtractor(cfg, device)
            pools = bank_for(root, cfg, key, sources["__".join(key)], extractor)
            for index, row in enumerate(pending, 1):
                features, pixel_boxes = query_views(extractor, row)
                residual, distance, four = residual_views(features, pools, extractor.projection, cfg)
                boxes = normalized_boxes(pixel_boxes, row["native_size"])
                data = dict(residual=residual.cpu().numpy(), distance=distance.cpu().numpy(),
                            four_distance=four.cpu().numpy(), boxes=boxes, pixel_boxes=np.asarray(pixel_boxes, np.int32))
                if target:
                    data = predict_maps(data, cfg, model, decision, device)
                path = artifact_path(root, row, stage)
                atomic_npz(path, **data)
                immutable(path.with_suffix(".json"), dict(identity=identity, sha=heat.sha256(path)))
                if index == 1 or index % 10 == 0 or index == len(pending):
                    print(f"{stage} {key}: {index}/{len(pending)} (pending at start)", flush=True)
    finally:
        if extractor is not None:
            extractor.close()


def lock_artifacts(root, cfg, rows, stage):
    target = stage == "predictions"
    identity = dict(config=heat.fingerprint(cfg), decision=heat.sha256(root / "decision.json") if target else None)
    files = {}
    for row in rows:
        if (row["partition"] == "eval") != target:
            continue
        path = artifact_path(root, row, stage)
        if not published(path, identity):
            raise ValueError(f"Cannot seal incomplete {stage}: {row['id']}")
        files[row["id"]] = heat.read_json(path.with_suffix(".json"))["sha"]
    lock = dict(identity=identity, files=files)
    immutable(root / (stage + "_lock.json"), lock)
    return lock


class SourceData(torch.utils.data.Dataset):
    def __init__(self, root, cfg, rows):
        self.root, self.cfg, self.rows = root, cfg, rows
        for row in rows:
            if row["partition"] not in ("train", "val") or row["dataset"] != "visa":
                raise ValueError("Target labels cannot enter T3 training or source calibration")
            unchanged(row, masks=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = artifact_path(self.root, row, "source")
        # All bytes were verified once by lock_artifacts before training starts.
        with np.load(path, allow_pickle=False) as archive:
            data = {key: torch.from_numpy(archive[key].astype(np.float32)) for key in
                    ("residual", "distance", "four_distance", "boxes")}
            coverage, _ = source_labels(row, archive["pixel_boxes"].tolist(), data["residual"].shape[-1], [], [])
        return dict(**data, coverage=coverage)


def normal_rms(data):
    shape = (len(data.cfg["layers"]), 2)
    sums, counts = np.zeros(shape), np.zeros(shape)
    for item in data:
        x = item["residual"].numpy().astype(np.float64)
        for index, views in enumerate((x[:1], x[1:])):
            sums[:, index] += np.square(views).sum(axis=(0, 2, 3, 4))
            counts[:, index] += views.shape[0]*np.prod(views.shape[2:])
    scale = np.sqrt(sums/counts)
    if not np.isfinite(scale).all() or (scale < 1e-8).any():
        raise ValueError("Degenerate full-memory source RMS")
    return scale.tolist()


def prompt_bank(root, cfg, device, create=False):
    path = root / "text_bank.npz"
    meta = path.with_suffix(".json")
    if create and not meta.exists():
        _, states = encode_text_bank(cfg, cfg["prompts"], device)
        atomic_npz(path, paired_states=states)
        immutable(meta, dict(config=heat.fingerprint(cfg), sha=heat.sha256(path)))
    data = heat.read_json(meta)
    if data["config"] != heat.fingerprint(cfg):
        raise ValueError("Stale frozen prompt bank")
    return artifact_read(path, data["sha"])["paired_states"]


def new_head(cfg, states, device):
    return TextMatcher(len(cfg["layers"]), cfg["feature_dim"], states, MODES["T3"], cfg["hidden"]).to(device)


@torch.inference_mode()
def view_maps(batch, model, scale, calibration):
    distance = batch["distance"].mean(2, keepdim=True)
    four = batch["four_distance"].mean(2, keepdim=True)
    text = scores.calibrated_map(model, "text", batch, scale, "HR", calibration)
    return distance, four, text


@torch.inference_mode()
def all_maps(batch, cfg, model, scale, calibration, strength, size):
    distance, four, text = view_maps(batch, model, scale, calibration)
    full = positive_text_fusion(distance, text, strength)
    return {name: fuse_views(maps, batch["boxes"], size, high, cfg["high_weight"])[0, 0].cpu().numpy()
            for name, maps, high in (("four_hr", four, True), ("full_hr", distance, True),
                                    ("dual_hr", full, True), ("dual_global", full, False))}


@torch.inference_mode()
def validate(model, data, scale, calibration, cfg, device, strengths):
    """Compute source-only class-macro metrics at a smaller fixed grid."""
    model.eval()
    size = cfg["selection_size"]
    masks, maps, categories = [], {strength: [] for strength in strengths}, []
    for item, row in zip(data, data.rows):
        batch = scores.batch_to(item, device)
        visual, _, text = view_maps(batch, model, scale, calibration)
        visual = fuse_views(visual, batch["boxes"], size, True, cfg["high_weight"])[0, 0].cpu().numpy()
        # Clamping is per view. Stitching is linear once the increment is nonnegative.
        text = fuse_views(text.clamp_min(0), batch["boxes"], size, True, cfg["high_weight"])[0, 0].cpu().numpy()
        for strength in strengths:
            maps[strength].append(visual if strength == 0 else visual + strength*text)
        masks.append(evaluation_truth(row, size)[0])
        categories.append(row["category"])
    return {strength: scores.metric_point(masks, values, categories, cfg["pixel_fpr"])
            for strength, values in maps.items()}


def quality(point):
    return (point["P_AP"] + point["PRO_exact"]) / 2


@torch.inference_mode()
def thresholds(cal, cfg, model, scale, calibration, strength, device):
    maxima, pixels = ({m: [] for m in METHODS} for _ in range(2))
    for item in cal:
        batch = scores.batch_to(item, device)
        for name, values in all_maps(batch, cfg, model, scale, calibration, strength, cfg["eval_size"]).items():
            maxima[name].append(float(values.max()))
            pixels[name].append(values.ravel()[::max(1, values.size//8192)])
    states = {}
    for name in METHODS:
        normal = np.concatenate(pixels[name])
        image = float(np.quantile(maxima[name], 1-cfg["image_fpr"], method="higher"))
        pixel = float(np.quantile(normal, 1-cfg["pixel_fpr"], method="higher"))
        display = max(1e-6, float(np.quantile(normal, .75)-np.quantile(normal, .25)), .15 * pixel)
        states[name] = dict(image=image, pixel=pixel, display_scale=display, normal_images=len(cal),
                            observed_cal_image_fpr=float(np.mean(np.asarray(maxima[name]) > image)))
    return states


def train(root, device):
    cfg, rows = cfg_and_rows(root)
    if (root / "decision.json").exists():
        selection(root, cfg)
        print("T3 training and source calibration are already sealed", flush=True)
        return
    lock_artifacts(root, cfg, rows, "source")
    train_rows, val_rows, cal_rows = source_parts(rows, cfg["calibration_ids"])
    train_data, val, cal = (SourceData(root, cfg, split) for split in (train_rows, val_rows, cal_rows))
    stats = root / "normal_rms.json"
    identity = dict(config=heat.fingerprint(cfg), source_lock=heat.sha256(root / "source_lock.json"))
    if not stats.exists():
        immutable(stats, dict(identity=identity, rms=normal_rms(cal)))
    stored = heat.read_json(stats)
    if stored["identity"] != identity:
        raise ValueError("Stale normal RMS")
    rms = stored["rms"]
    scale = torch.tensor(rms, dtype=torch.float32, device=device)
    states = prompt_bank(root, cfg, device, create=True)
    torch.manual_seed(cfg["seed"])
    model = new_head(cfg, states, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=.01)
    steps = math.ceil(len(train_data) / cfg["batch_size"]) * cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: .05 + .95 * (1 + math.cos(math.pi * min(step, steps) / steps)) / 2)
    last, snapshot = root / "t3_last.pt", root / "t3_selected.pt"
    identity.update(rms=heat.sha256(stats), prompt_bank=heat.sha256(root / "text_bank.npz"))
    start, history, best = 0, [], None
    if last.exists():
        checkpoint = read_torch(last, "cpu")
        if checkpoint["identity"] != identity:
            raise ValueError("T3 resume identity changed")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start, history, best = checkpoint["epoch"], checkpoint["history"], checkpoint["best"]
    for epoch in range(start, cfg["epochs"]):
        torch.manual_seed(cfg["seed"] + 100003 * (epoch + 1))
        model.train()
        generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
        loader = torch.utils.data.DataLoader(train_data, batch_size=cfg["batch_size"], shuffle=True, generator=generator)
        losses = 0.
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            residual = scores.scaled_residual(batch, scale, "HR")
            loss = text_loss(model, residual, batch["coverage"], beta=cfg["high_weight"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite T3 loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses += float(loss.detach()) * len(residual)
        calibration = scores.fit_calibration(model, "text", cal, scale, "HR", cfg, device)
        point = validate(model, val, scale, calibration, cfg, device, (.05,))[.05]
        score = quality(point)
        if best is None or score > best["quality"]:
            best = dict(epoch=epoch+1, quality=score, calibration=calibration,
                        state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        history.append(dict(epoch=epoch+1, loss=losses/len(train_data), source_val_quality=score, best_epoch=best["epoch"]))
        save_torch(last, dict(identity=identity, epoch=epoch+1, history=history, best=best,
                              state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                              scheduler=scheduler.state_dict()))
        heat.write_json(root / "training_history.json", history)
        print(f"Fresh T3 epoch {epoch+1}/{cfg['epochs']}: loss={history[-1]['loss']:.5f}, source VAL Q={score:.5f}", flush=True)
    model.load_state_dict(best["state_dict"])
    calibration = best["calibration"]
    candidates = validate(model, val, scale, calibration, cfg, device, (0., .01, .025, .05, .1, .25))
    strength = max((v for v in candidates if v > 0), key=lambda v: (quality(candidates[v]), -v))
    # Always measure the text ablation. A source-only recommendation may still prefer pure distance.
    recommended = strength if quality(candidates[strength]) > quality(candidates[0.]) else 0.
    state = thresholds(cal, cfg, model, scale, calibration, strength, device)
    save_torch(snapshot, dict(identity=identity, epoch=best["epoch"], state_dict=best["state_dict"]))
    immutable(root / "decision.json", dict(config=heat.fingerprint(cfg), snapshot_sha=heat.sha256(snapshot),
        prompt_sha=heat.sha256(root / "text_bank.npz"), source_lock=identity["source_lock"], epoch=best["epoch"],
        rms=rms, text_calibration=calibration, text_strength=strength, source_recommended_strength=recommended,
        source_val={str(k): v for k, v in candidates.items()}, thresholds=state))
    print(f"Selected epoch={best['epoch']}, evaluated positive lambda={strength}, source recommendation={recommended}", flush=True)


def selection(root, cfg):
    value = heat.read_json(root / "decision.json")
    if (value["config"] != heat.fingerprint(cfg) or value["snapshot_sha"] != heat.sha256(root / "t3_selected.pt")
            or value["prompt_sha"] != heat.sha256(root / "text_bank.npz")
            or value["source_lock"] != heat.sha256(root / "source_lock.json")):
        raise ValueError("Selected T3 or source provenance changed")
    return value


def load_selected(root, cfg, device):
    decision = selection(root, cfg)
    model = new_head(cfg, prompt_bank(root, cfg, device), device)
    snapshot = read_torch(root / "t3_selected.pt", "cpu")
    model.load_state_dict(snapshot["state_dict"])
    return model.eval().requires_grad_(False), decision


def predict_maps(data, cfg, model, decision, device):
    batch = {k: torch.as_tensor(data[k], device=device)[None].float() for k in
             ("residual", "distance", "four_distance", "boxes")}
    scale = torch.tensor(decision["rms"], dtype=torch.float32, device=device)
    values = all_maps(batch, cfg, model, scale, decision["text_calibration"], decision["text_strength"], cfg["eval_size"])
    if any(not np.isfinite(array).all() for array in values.values()):
        raise ValueError("Invalid nonfinite target prediction")
    return values


def evaluation_context(root):
    cfg, rows = cfg_and_rows(root)
    decision = selection(root, cfg)
    lock_path = root / "predictions_lock.json"
    lock = heat.read_json(lock_path)
    identity = dict(config=heat.fingerprint(cfg), decision=heat.sha256(root / "decision.json"))
    target = [r for r in rows if r["partition"] == "eval"]
    if lock["identity"] != identity or set(lock["files"]) != {r["id"] for r in target}:
        raise ValueError("Expected complete locked predictions before opening target masks")
    return cfg, decision, lock, grouped(target), heat.sha256(lock_path)


def evaluate(root, shard):
    cfg, decision, lock, groups, lock_sha = evaluation_context(root)
    if not 0 <= shard < cfg["shards"]:
        raise ValueError("Invalid shard")
    refs = heat.read_json(root / "references.json")
    for index, (key, rows) in enumerate(groups.items()):
        if index % cfg["shards"] != shard:
            continue
        name = "__".join(key)
        path = root / "metrics" / (name + ".json")
        identity = dict(lock=lock_sha, masks={r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r in rows})
        if path.exists():
            if heat.read_json(path)["identity"] != identity:
                raise ValueError(f"Stale metrics: {path}")
            continue
        masks = np.stack([evaluation_truth(r, cfg["eval_size"])[0] for r in rows])
        labels = np.array([bool(r["mask_path"]) for r in rows])
        categories, cases_by_method = {}, {}
        # Read a single arm into memory at a time to bound full-cohort metric RAM.
        for method in METHODS:
            maps = np.empty(masks.shape, np.float32)
            for i, row in enumerate(rows):
                artifact = artifact_path(root, row, "predictions")
                if method == next(iter(METHODS)) and heat.sha256(artifact) != lock["files"][row["id"]]:
                    raise ValueError(f"Locked prediction changed: {artifact}")
                with np.load(artifact, allow_pickle=False) as arrays:
                    maps[i] = arrays[method]
            state = decision["thresholds"][method]
            point = corrected_metrics(masks, maps, labels, state["pixel"])
            if not masks.any():
                point["F1_best"] = None
            cases = {r["id"]: image_diagnosis(values, truth, bool(label), state["image"], state["pixel"])
                     for r, values, truth, label in zip(rows, maps, masks, labels)}
            count = Counter(case["outcome"] for case in cases.values())
            dice = [r["dice"] for r in cases.values() if r["dice"] is not None]
            normal, abnormal = int((~labels).sum()), int(labels.sum())
            point.update(dataset=key[0], category=key[1], method=method, normal_images=normal, abnormal_images=abnormal,
                         normal_references=4 if method == "four_hr" else len(refs[name]),
                         annotation_kind="bounding_box" if key[0] == "ld" else "as_provided_mask",
                         image_FPR=count["FP"]/normal if normal else None, image_recall=count["TP"]/abnormal if abnormal else None,
                         mean_dice=float(np.mean(dice)) if dice else None,
                         empty_masks=sum(p["empty_anomaly_mask"] for p in cases.values()),
                         **{k: count[k] for k in ("TP", "TN", "FP", "FN")})
            categories[method], cases_by_method[method] = point, cases
        immutable(path, dict(identity=identity, categories=categories, cases=cases_by_method))
        print(f"Evaluated {key}: {len(rows)} target images × {len(METHODS)} methods", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("preflight", "prepare", "export", "train", "predict", "lock", "evaluate", "report"))
    p.add_argument("--work-dir", required=True, type=Path)
    p.add_argument("--cohort-dir", type=Path)
    p.add_argument("--data-roots", default="{}")
    p.add_argument("--dino-repo-dir", type=Path, default=Path("dinov3"))
    p.add_argument("--dino-weights", type=Path, default=Path("dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"))
    p.add_argument("--clip-weights", type=Path, default=Path("CLIP/ckpt/ViT-L-14-336px.pt"))
    p.add_argument("--dino-model-name", default="dinov3_vitl16")
    p.add_argument("--layers", default="5,11,17,23")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--report-only", action="store_true")
    for name, default in (("shards", 1), ("shard", 0), ("seed", 42), ("epochs", 15), ("batch-size", 4),
                          ("image-size", 512), ("patch-size", 16), ("input-dim", 1024), ("feature-dim", 256),
                          ("hidden", 256), ("eval-size", 512), ("selection-size", 128),
                          ("query-chunk", 1024), ("bank-chunk", 16384)):
        p.add_argument("--"+name, type=int, default=default)
    for name, default in (("image-fpr", .05), ("pixel-fpr", .01), ("high-weight", .25), ("tile-fraction", .6), ("lr", .0001), ("sample-fraction", .1)):
        p.add_argument("--"+name, type=float, default=default)
    args = p.parse_args()
    for field in ("work_dir", "cohort_dir", "dino_repo_dir", "dino_weights", "clip_weights"):
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, value.resolve())
    root = args.work_dir
    if args.stage == "preflight":
        input_paths(root, args.cohort_dir)
        if args.report_only:
            evaluation_context(root)
    elif args.stage == "prepare":
        prepare(args)
    elif args.stage in ("export", "predict"):
        run_features(root, args.shard, torch.device(args.device), "source" if args.stage == "export" else "predictions")
    elif args.stage == "train":
        train(root, torch.device(args.device))
    elif args.stage == "lock":
        cfg, rows = cfg_and_rows(root)
        selection(root, cfg)
        lock = lock_artifacts(root, cfg, rows, "predictions")
        print(f"All {len(lock['files'])} target predictions locked before opening target labels", flush=True)
    elif args.stage == "evaluate":
        evaluate(root, args.shard)
    else:
        from build_full_memory_residual_report import build_report
        build_report(root, args.sample_fraction)


if __name__ == "__main__":
    main()
