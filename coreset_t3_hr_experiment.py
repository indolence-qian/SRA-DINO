#!/usr/bin/env python3
"""Frozen T3-only, five-view anomaly detection with a coreset normal bank."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import render_four_dataset_heatmaps as heat
from fixed_text_configuration import load_preset
from patchcore_hr_experiment import grouped, immutable, normal_catalog
from tools import coreset_t3_hr
from tools.patchcore_hr import image_diagnosis, make_bank, stable_seed
from tools.residual_text_runtime import FrozenDinoExtractor, atomic_npz, normalized_boxes, read_torch, unchanged
from tools.text_ablation import MODES, TextMatcher, corrected_metrics, evaluation_truth, text_geometry

REPO = Path(__file__).resolve().parent
PROTOCOL = "coreset_soft_residual_t3_hr_v1"
MODEL_FILES = ("coreset_t3_hr_experiment.py", "tools/coreset_t3_hr.py", "tools/patchcore_hr.py",
               "patchcore_hr_experiment.py", "tools/text_ablation.py", "tools/residual_text_runtime.py",
               "tools/residual_text.py", "tools/reference_highres.py", "residual_text_experiment.py")
GEOMETRY = ("dino_repo_dir", "dino_model_name", "dino_weights", "dino_sha", "backbone_code", "layers",
            "input_dim", "feature_dim", "data_seed", "image_size", "patch_size", "eval_size", "tile_fraction",
            "high_weight", "precision", "hidden")


def separate_output(root, *inputs):
    if any(root == path or root in path.parents or path in root.parents for path in inputs):
        raise ValueError("WORK_DIR must be separate from the input experiments")


def text_inputs(text_root, parent_override=None):
    preset = load_preset()
    text_config = text_root / "config.json"
    cfg = heat.read_json(text_config)
    parent = (parent_override or Path(cfg["base_work_dir"])).resolve()
    settings = cfg["settings"]
    if (cfg["protocol"] != "frozen_visual_text_readouts_v1" or len(cfg["prompts"]) != 24 or
            len(cfg["templates"]) != 3 or settings["high_weight"] != preset["high_weight"]):
        raise ValueError("Expected the pinned 24-pair T3 experiment")
    for name in ("config.json", "manifest.json", "normal_stats.json"):
        if heat.sha256(parent / name) != cfg["parent_artifacts"][name]:
            raise ValueError(f"Pinned T3 parent artifact changed: {name}")
    parent_cfg = heat.read_json(parent / "config.json")
    if heat.fingerprint(parent_cfg) != cfg["base_fingerprint"]:
        raise ValueError("Pinned T3 parent configuration changed")
    bank = text_root / "text_bank.npz"
    bank_meta = heat.read_json(bank.with_suffix(".json"))
    snapshot = text_root / "heads" / f"seed{preset['seed']}" / "T3" / f"through{preset['horizon']}.pt"
    bank_sha = heat.sha256(bank)
    if bank_meta["sha"] != bank_sha or bank_meta["fingerprint"] != heat.fingerprint(cfg):
        raise ValueError("The T3 prompt bank does not match its original text configuration")
    if heat.sha256(snapshot) != preset["text_sha"]:
        raise ValueError(f"Expected pinned T3 snapshot SHA256 {preset['text_sha']}: {snapshot}")
    stats = heat.read_json(parent / "normal_stats.json")
    rms = np.asarray(stats["rms"]["residual"], dtype=np.float32)
    if (stats["fingerprint"] != cfg["base_fingerprint"] or rms.shape != (len(settings["layers"]), 2) or
            not np.isfinite(rms).all() or (rms <= 0).any()):
        raise ValueError("Invalid frozen T3 residual RMS")
    source = heat.read_json(parent / "manifest.json")
    cal_ids = set(parent_cfg["calibration_ids"])
    cal = [r for r in source if r["id"] in cal_ids]
    if not cal or {r["id"] for r in cal} != cal_ids or any(
            r["dataset"] != "visa" or r["partition"] != "train" or r["mask_path"] for r in cal):
        raise ValueError("Expected the original held-out VisA normal CAL images")
    provenance = dict(snapshot=str(snapshot), snapshot_sha=preset["text_sha"], epoch=preset["text_epoch"],
                      seed=preset["seed"], horizon=preset["horizon"], prompt_bank=str(bank), prompt_bank_sha=bank_sha,
                      fingerprint=heat.fingerprint(cfg), rms=rms.tolist(),
                      text_config_sha=heat.sha256(text_config), parent_config_sha=cfg["parent_artifacts"]["config.json"],
                      parent_manifest_sha=cfg["parent_artifacts"]["manifest.json"],
                      parent_rms_sha=cfg["parent_artifacts"]["normal_stats.json"])
    return settings, provenance, source, cal, parent


def prepare(args):
    root = args.work_dir.resolve()
    cohort = args.cohort_dir.resolve()
    text_root = args.text_work_dir.resolve()
    separate_output(root, cohort, text_root, *(p.resolve() for p in (args.text_parent_dir,) if p))
    settings, t3, source, cal, parent = text_inputs(text_root, args.text_parent_dir)
    separate_output(root, parent)
    if min(args.shards, args.bank_budget, args.candidate_limit, args.projection_dim, args.query_chunk) < 1:
        raise ValueError("Shards and bank/search budgets must be positive")
    if args.bank_budget < 2 or args.candidate_limit < args.bank_budget:
        raise ValueError("Need candidate-limit >= bank-budget >= 2")
    if (not math.isfinite(args.temperature) or args.temperature <= 0 or
            not 0 < args.image_fpr < 1 or not 0 < args.pixel_fpr < 1):
        raise ValueError("Need positive temperature and FPR targets in (0,1)")
    old = heat.read_json(cohort / "config.json")
    manifest_file = cohort / "manifest.json"
    manifest_sha = heat.sha256(manifest_file)
    if old["protocol"] != heat.PROTOCOL or manifest_sha != old["manifest_sha"]:
        raise ValueError("Expected the unchanged four-dataset v1 manifest")
    original = heat.read_json(manifest_file)
    targets = [r for r in original if r["partition"] == "eval"]
    if {r["dataset"] for r in targets} != set(heat.TARGETS):
        raise ValueError("The target cohort must contain MVTec, BTAD, MPDD and LD")
    rows = cal + targets
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate query IDs")
    for row in rows:
        for field in ("id", "dataset", "category"):
            heat.component(row[field])

    data_roots = json.loads(args.data_roots)
    if not isinstance(data_roots, dict) or set(data_roots) - {"visa", *heat.TARGETS}:
        raise ValueError("DATA_ROOTS_JSON must map dataset names to TRAIN roots")
    cfg = {name: settings[name] for name in GEOMETRY}
    cfg.update(protocol=PROTOCOL, t3=t3, cohort_manifest_sha=manifest_sha,
               geometry="1 global + 4 native local crops, same frozen DINO and T3 input geometry",
               normal_count=32, memory_seed=args.memory_seed, shards=args.shards,
               temperature=args.temperature, bank_budget=args.bank_budget, candidate_limit=args.candidate_limit,
               projection_dim=args.projection_dim, query_chunk=args.query_chunk, image_fpr=args.image_fpr, pixel_fpr=args.pixel_fpr,
               data_roots=data_roots, code={name: heat.sha256(REPO / name) for name in MODEL_FILES},
               torch_version=str(torch.__version__), numpy_version=np.__version__)
    if (root / "config.json").exists():
        saved = configuration(root)
        if any(saved[key] != value for key, value in cfg.items()):
            raise ValueError("Inputs or settings changed; use a new WORK_DIR")
        return

    candidates = grouped(normal_catalog(cfg, grouped(rows), data_roots))
    blocked = {r["rgb_sha"] for r in source + original}
    references = {}
    for key in grouped(rows):
        chosen = []
        ordered = sorted(candidates.get(key, []), key=lambda r: (stable_seed(args.memory_seed, r["rgb_sha"]), r["id"]))
        for row in ordered:
            if row["mask_path"] or row["partition"] != "reference":
                raise ValueError(f"Expected only labeled normal TRAIN references: {key}")
            if row["rgb_sha"] in blocked:
                continue
            blocked.add(row["rgb_sha"])
            chosen.append(row)
            if len(chosen) == cfg["normal_count"]:
                break
        if not chosen:
            raise ValueError(f"No unique normal TRAIN references: {key}")
        references["__".join(key)] = chosen
        print(f"Normal TRAIN references {key}: {len(chosen)}/32", flush=True)
    immutable(root / "manifest.json", rows)
    immutable(root / "references.json", references)
    cfg.update(manifest_sha=heat.sha256(root / "manifest.json"), references_sha=heat.sha256(root / "references.json"))
    immutable(root / "config.json", cfg)


def configuration(root):
    cfg = heat.read_json(root / "config.json")
    if cfg["protocol"] != PROTOCOL:
        raise ValueError("Expected a separate coreset T3 HR run directory")
    for path, expected in ((root / "manifest.json", cfg["manifest_sha"]), (root / "references.json", cfg["references_sha"]),
                           *((REPO / name, sha) for name, sha in cfg["code"].items())):
        if heat.sha256(path) != expected:
            raise ValueError(f"Sealed input changed: {path}")
    return cfg


class Inference:
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        dino_dir = Path(cfg["dino_repo_dir"])
        code = {str(p.relative_to(dino_dir)): heat.sha256(p) for p in sorted(dino_dir.rglob("*.py"))}
        if heat.fingerprint(code) != cfg["backbone_code"]:
            raise ValueError("Frozen DINO source changed")
        t3 = cfg["t3"]
        for name in ("snapshot", "prompt_bank"):
            if heat.sha256(t3[name]) != t3[name + "_sha"]:
                raise ValueError(f"Frozen T3 {name} changed")
        check = read_torch(t3["snapshot"], "cpu")
        identity = dict(fingerprint=t3["fingerprint"], text_bank=t3["prompt_bank_sha"], seed=t3["seed"], arm="T3")
        if check["identity"] != identity or check["epoch"] != t3["epoch"]:
            raise ValueError("Frozen T3 head identity changed")
        with np.load(t3["prompt_bank"], allow_pickle=False) as archive:
            states = archive["paired_states"].copy()
        if states.shape[:3] != (24, 2, 3):
            raise ValueError("Expected 24 paired text directions and 3 templates")
        self.text = TextMatcher(len(cfg["layers"]), cfg["feature_dim"], states, MODES["T3"], cfg["hidden"])
        _, directions, _, _ = text_geometry(states)
        if not torch.allclose(check["state_dict"]["directions"], directions, atol=1e-6, rtol=1e-5):
            raise ValueError("Pinned T3 directions differ from its prompt states")
        self.text.load_state_dict(check["state_dict"])
        self.text = self.text.eval().requires_grad_(False).to(device)
        self.rms = torch.tensor(t3["rms"], dtype=torch.float32, device=device)
        self.calibration = check["calibration"]
        self.extractor = FrozenDinoExtractor(cfg, device)

    def views(self, row):
        unchanged(row)
        with Image.open(row["image_path"]) as image:
            views, boxes = self.extractor.views(image.convert("RGB"))
        return torch.stack(views), normalized_boxes(boxes, row["native_size"])


def read_npz(path, sha):
    if heat.sha256(path) != sha:
        raise ValueError(f"Sealed array changed: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def groups_for(root, partition):
    return grouped(r for r in heat.read_json(root / "manifest.json") if (r["partition"] == "eval") == (partition == "eval"))


def bank_path(root, key):
    return root / "banks" / ("__".join(key) + ".npz")


def score_path(root, partition, row):
    return root / partition / (row["id"] + ".npz")


def score_map(path, sha, side):
    arrays = read_npz(path, sha)
    values = arrays.get("score")
    if set(arrays) != {"score"} or values.shape != (side, side) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError(f"Invalid score map: {path}")
    return values


def seal_path(root, partition):
    return root / partition / "locked.json"


def thresholds(root, cfg):
    path = root / "thresholds.json"
    state = heat.read_json(path)
    if state["fingerprint"] != heat.fingerprint(cfg) or state["cal_lock_sha"] != heat.sha256(seal_path(root, "cal")):
        raise ValueError("Source calibration changed")
    return state


def run_predictions(args, partition):
    root = args.work_dir
    cfg = configuration(root)
    if not 0 <= args.shard < cfg["shards"]:
        raise ValueError("Invalid shard index")
    threshold_sha = None
    if partition == "eval":
        thresholds(root, cfg)
        threshold_sha = heat.sha256(root / "thresholds.json")
    refs = heat.read_json(root / "references.json")
    fingerprint = heat.fingerprint(cfg)
    device = torch.device(args.device)
    model = None
    try:
        for index, (key, queries) in enumerate(groups_for(root, partition).items()):
            if partition == "eval" and index % cfg["shards"] != args.shard:
                continue
            name = "__".join(key)
            path = bank_path(root, key)
            metadata = path.with_suffix(".json")
            reference_ids = [r["id"] for r in refs[name]]
            if metadata.exists():
                audit = heat.read_json(metadata)
                if audit["fingerprint"] != fingerprint or audit["references"] != reference_ids:
                    raise ValueError(f"Stale normal bank: {key}")
                bank = read_npz(path, audit["sha"])
            else:
                if seal_path(root, partition).exists():
                    raise ValueError(f"Cannot replace a sealed normal bank: {key}")
                model = model or Inference(cfg, device)
                normal_views = []
                for row in refs[name]:
                    views, _ = model.views(row)
                    normal_views.append(views.cpu().half())
                normal = torch.stack(normal_views)
                bank, pools = make_bank(normal, {"references": "more", "sampler": "coreset"}, cfg,
                                        stable_seed(cfg["memory_seed"], key), device)
                del normal, normal_views, views
                atomic_npz(path, **bank)
                immutable(metadata, dict(fingerprint=fingerprint, references=reference_ids, pools=pools, sha=heat.sha256(path)))
                print(f"Coreset bank {key}: {len(reference_ids)}/32 normal images", flush=True)
            bank = {name: torch.as_tensor(values, device=device) for name, values in bank.items() if "_indices_" not in name}
            identity = dict(fingerprint=fingerprint, bank_sha=heat.sha256(metadata), threshold_sha=threshold_sha)
            for i, row in enumerate(queries, 1):
                output = score_path(root, partition, row)
                sidecar = output.with_suffix(".json")
                if sidecar.exists():
                    info = heat.read_json(sidecar)
                    if info["identity"] != identity or heat.sha256(output) != info["sha"]:
                        raise ValueError(f"Stale prediction: {output}")
                    continue
                if seal_path(root, partition).exists():
                    raise ValueError(f"Cannot replace sealed prediction: {output}")
                model = model or Inference(cfg, device)
                views, boxes = model.views(row)
                values = coreset_t3_hr.predict(views, boxes, bank, model.extractor.projection, model.text, model.rms,
                                               model.calibration, cfg)
                if values.shape != (cfg["eval_size"],)*2 or not np.isfinite(values).all():
                    raise ValueError(f"Invalid T3 score map for {row['id']}")
                atomic_npz(output, score=values.astype(np.float32, copy=False))
                immutable(sidecar, dict(identity=identity, sha=heat.sha256(output)))
                if i == 1 or i % 10 == 0 or i == len(queries):
                    print(f"{partition} {key}: {i}/{len(queries)} five-view predictions", flush=True)
            del bank
    finally:
        if model is not None:
            model.extractor.close()


def seal(root, cfg, partition):
    threshold_sha = heat.sha256(root / "thresholds.json") if partition == "eval" else None
    fingerprint = heat.fingerprint(cfg)
    scores, banks = {}, {}
    for key, rows in groups_for(root, partition).items():
        path = bank_path(root, key)
        metadata = path.with_suffix(".json")
        bank = heat.read_json(metadata)
        if bank["fingerprint"] != fingerprint or heat.sha256(path) != bank["sha"]:
            raise ValueError(f"Changed normal bank: {key}")
        bank_sha = heat.sha256(metadata)
        banks["__".join(key)] = bank_sha
        for row in rows:
            path = score_path(root, partition, row)
            info = heat.read_json(path.with_suffix(".json"))
            if info["identity"] != dict(fingerprint=fingerprint, bank_sha=bank_sha, threshold_sha=threshold_sha):
                raise ValueError(f"Unmatched prediction: {path}")
            score_map(path, info["sha"], cfg["eval_size"])
            scores[row["id"]] = info["sha"]
    lock = dict(fingerprint=fingerprint, threshold_sha=threshold_sha, banks=banks, scores=scores)
    immutable(seal_path(root, partition), lock)
    return lock


def calibrate(args):
    root = args.work_dir
    cfg = configuration(root)
    if (root / "thresholds.json").exists():
        thresholds(root, cfg)
        return
    run_predictions(args, "cal")
    lock = seal(root, cfg, "cal")
    maxima, samples = [], []
    for row in (r for rows in groups_for(root, "cal").values() for r in rows):
        values = score_map(score_path(root, "cal", row), lock["scores"][row["id"]], cfg["eval_size"])
        maxima.append(float(values.max()))
        samples.append(values.ravel()[::max(1, values.size//8192)])
    pixels = np.concatenate(samples)
    image = float(np.quantile(maxima, 1-cfg["image_fpr"], method="higher"))
    pixel = float(np.quantile(pixels, 1-cfg["pixel_fpr"], method="higher"))
    immutable(root / "thresholds.json", dict(image=image, pixel=pixel, normal_images=len(maxima),
        observed_cal_image_fpr=float(np.mean(np.array(maxima) > image)),
        display_scale=max(1e-6, float(np.quantile(pixels, .75)-np.quantile(pixels, .25))),
        fingerprint=heat.fingerprint(cfg), cal_lock_sha=heat.sha256(seal_path(root, "cal"))))
    print(f"Source CAL locked: {len(maxima)} normal VisA images, image threshold={image:.6g}, pixel threshold={pixel:.6g}", flush=True)


def evaluation_context(root):
    cfg = configuration(root)
    state = thresholds(root, cfg)
    lock_path = seal_path(root, "eval")
    lock = heat.read_json(lock_path)
    groups = groups_for(root, "eval")
    if (lock["fingerprint"] != heat.fingerprint(cfg) or lock["threshold_sha"] != heat.sha256(root / "thresholds.json") or
            set(lock["scores"]) != {r["id"] for rows in groups.values() for r in rows} or
            set(lock["banks"]) != {"__".join(key) for key in groups}):
        raise ValueError("Incomplete or stale evaluation prediction lock")
    return cfg, state, lock, groups, heat.sha256(lock_path)


def evaluate(args):
    root = args.work_dir
    cfg, state, lock, groups, lock_sha = evaluation_context(root)
    if not 0 <= args.shard < cfg["shards"]:
        raise ValueError("Invalid evaluation shard index")
    for index, (key, rows) in enumerate(groups.items()):
        if index % cfg["shards"] != args.shard:
            continue
        name = "__".join(key)
        path = root / "metrics" / (name + ".json")
        mask_hashes = {r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r in rows}
        identity = dict(lock_sha=lock_sha, masks=mask_hashes)
        if path.exists():
            if heat.read_json(path)["identity"] != identity:
                raise ValueError(f"Evaluation input changed: {key}")
            continue
        decoded = [evaluation_truth(row, cfg["eval_size"]) for row in rows]
        masks = np.stack([value[0] for value in decoded])
        labels = np.array([bool(row["mask_path"]) for row in rows])
        maps = np.stack([score_map(score_path(root, "eval", row), lock["scores"][row["id"]], cfg["eval_size"]) for row in rows])
        point = corrected_metrics(masks, maps, labels, state["pixel"])
        if not masks.any():
            point["F1_best"] = None
        cases = {row["id"]: image_diagnosis(values, truth, bool(label), state["image"], state["pixel"])
                 for row, values, truth, label in zip(rows, maps, masks, labels)}
        counts = {outcome: sum(p["outcome"] == outcome for p in cases.values()) for outcome in ("TP", "TN", "FP", "FN")}
        dice = [p["dice"] for p in cases.values() if p["dice"] is not None]
        normal, abnormal = int((~labels).sum()), int(labels.sum())
        bank_meta = bank_path(root, key).with_suffix(".json")
        if heat.sha256(bank_meta) != lock["banks"][name]:
            raise ValueError(f"Normal bank provenance changed: {key}")
        bank = heat.read_json(bank_meta)
        point.update(dataset=key[0], category=key[1], normal_images=normal, abnormal_images=abnormal,
                     normal_references=len(bank["references"]), bank_vectors=sum(r["selected"] for r in bank["pools"]),
                     image_FPR=counts["FP"]/normal if normal else None, image_recall=counts["TP"]/abnormal if abnormal else None,
                     mean_dice=float(np.mean(dice)) if dice else None,
                     empty_masks=sum(p["empty_anomaly_mask"] for p in cases.values()),
                     annotation_kind="bounding_box" if key[0] == "ld" else "as_provided_mask", **counts)
        immutable(path, dict(identity=identity, point=point, cases=cases, mask_audit=[value[1] for value in decoded]))
        print(f"Evaluated {key}: {len(rows)} images, FP={counts['FP']}, FN={counts['FN']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "calibrate", "predict", "lock", "evaluate", "report"))
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--cohort-dir", type=Path, default=Path("checkpoint/residual_hr_text_four_datasets_v1"))
    p.add_argument("--text-work-dir", type=Path, default=Path("checkpoint/text_comparison_v1"))
    p.add_argument("--text-parent-dir", type=Path)
    p.add_argument("--data-roots", default="{}")
    p.add_argument("--memory-seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=.07)
    p.add_argument("--bank-budget", type=int, default=4096)
    p.add_argument("--candidate-limit", type=int, default=8192)
    p.add_argument("--projection-dim", type=int, default=64)
    p.add_argument("--query-chunk", type=int, default=128)
    p.add_argument("--image-fpr", type=float, default=.05)
    p.add_argument("--pixel-fpr", type=float, default=.01)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--sample-fraction", type=float, default=.1)
    args = p.parse_args()
    args.work_dir = args.work_dir.resolve()
    if args.stage == "prepare":
        prepare(args)
    elif args.stage == "calibrate":
        calibrate(args)
    elif args.stage == "predict":
        run_predictions(args, "eval")
    elif args.stage == "lock":
        cfg = configuration(args.work_dir)
        thresholds(args.work_dir, cfg)
        seal(args.work_dir, cfg, "eval")
        print("All four target prediction sets locked before GT evaluation.", flush=True)
    elif args.stage == "evaluate":
        evaluate(args)
    else:
        from build_coreset_t3_hr_report import build_report
        build_report(args.work_dir, args.sample_fraction)


if __name__ == "__main__":
    main()
