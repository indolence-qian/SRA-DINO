#!/usr/bin/env python3
"""Read-only replay of the frozen Coreset32 run for a ten-image LD pilot."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import os

import numpy as np
import torch
from torch.nn.functional import normalize

import build_coreset32_ld_report as paper
from build_ld_dino_layers import patch_distances
import coreset32_residual_experiment as core
import full_memory_residual_experiment as frozen
import render_four_dataset_heatmaps as heat
from tools.coreset32_residual import add_candidates, candidate_plan, finish_bank
from tools.ld_layer_study import BLOCKS, WEIGHTS, comparisons, select_panel, thresholds, weighted_maps
from tools.residual_text import image_geometry

ROOT = Path(__file__).resolve().parent
PROTOCOL = "ld_layer_weights_v1"
LAYERS = [b - 1 for b in BLOCKS]


def load_layer_index(folder, lock_sha):
    """Validate the existing LD layer export once. Per-case files are checked on use."""
    if folder is None or not folder.exists():
        return {}
    if not all((folder / f).is_file() for f in ("asset_manifest.json", "analysis.json", "dino_layer_analysis.json")):
        print(f"Incomplete optional LD layer export at {folder}. Using frozen DINO replay.", flush=True)
        return {}
    hashes = heat.read_json(folder / "asset_manifest.json")["files"]
    for name in ("analysis.json", "dino_layer_analysis.json"):
        if heat.sha256(folder / name) != hashes[name]:
            raise ValueError(f"Changed layer report: {name}")
    if heat.read_json(folder / "analysis.json")["provenance"]["final_prediction_lock_sha256"] != lock_sha:
        raise ValueError("Layer report was exported from a different parent run")
    data = heat.read_json(folder / "dino_layer_analysis.json")
    if not set(BLOCKS) <= set(data["blocks"]):
        return {}
    result = {}
    for item in data["cases"]:
        path = (folder / item["scores"]).resolve()
        if not path.is_relative_to(folder):
            raise ValueError("Layer file outside export")
        if path.is_file():
            result[item["id"]] = path, hashes[item["scores"]]
    return result


def cached_layers(entry, row, cfg):
    values = frozen.artifact_read(*entry)
    layers = values["layers"].tolist()
    boxes = frozen.normalized_boxes(image_geometry(*row["native_size"], cfg["tile_fraction"]), row["native_size"])
    if (len(layers) != len(set(layers)) or not set(LAYERS) <= set(layers)
            or not np.array_equal(values["boxes"], boxes)):
        raise ValueError(f"Incompatible layer cache for {row['id']}")
    return values["patch_distances"][:, [layers.index(i) for i in LAYERS]], boxes


def first_bank(work, cfg, key, refs, extractor):
    """A separate B1 bank on exactly the original references. B1 is index 0 in the 24-layer export."""
    path = work / "first_banks" / ("__".join(key) + ".npz")
    meta = path.with_suffix(".json")
    identity = dict(config=heat.fingerprint(cfg), references=[r["id"] for r in refs])
    if not meta.exists():
        print(f"B1: deriving a new diagnostic Coreset from {len(refs)} frozen references for {key}", flush=True)
        first = dict(cfg, layers=[0])
        plan = {k: v for k, v in candidate_plan(first, len(refs), key).items() if k[0] == "core"}
        for i, r in enumerate(refs):
            views, _ = frozen.query_views(extractor, r)
            add_candidates(plan, i, views[:, :1].half().cpu().numpy())
        arrays, selection = finish_bank(plan, first, key, extractor.device)
        frozen.atomic_npz(path, **arrays)
        frozen.immutable(meta, dict(identity=identity, sha=heat.sha256(path), selection=selection))
    saved = heat.read_json(meta)
    if saved["identity"] != identity:
        raise ValueError(f"Different first-block bank: {key}")
    data = frozen.artifact_read(path, saved["sha"])
    return {k: normalize(torch.as_tensor(x, device=extractor.device, dtype=torch.float32), dim=-1)
            for k, x in data.items() if not k.endswith("_indices")}


@torch.inference_mode()
def source_bonus(residual, boxes, cfg, decision, model, device):
    x = torch.as_tensor(residual, device=device, dtype=torch.float32)[None]
    rms = x.new_tensor(decision["rms"])
    text = frozen.scores.calibrated_map(model, "text", {"residual": x}, rms, "HR", decision["text_calibration"])
    added = text.clamp_min(0) * decision["text_strength"]
    return frozen.fuse_views(added, torch.as_tensor(boxes)[None], cfg["eval_size"], True,
                             cfg["high_weight"])[0, 0].cpu().numpy()


@torch.inference_mode()
def replay(args, cfg, decision, refs, rows, index, identity):
    """Cache five-view distances. Never create or replace a file under the paper run."""
    root, work = args.final_dir, args.work_dir
    device = torch.device(args.device)
    source = heat.read_json(root / "source_lock.json")
    if source["identity"] != dict(config=heat.fingerprint(cfg), decision=None):
        raise ValueError("Incompatible source features")
    model = extractor = None
    files = {}
    try:
        for key, group in frozen.grouped(rows).items():
            name = "__".join(key)
            first = pools = None
            for r in group:
                target = r["dataset"] == "ld"
                rid = heat.component(r["id"])
                path = work / "evidence" / (rid + ".npz")
                meta = path.with_suffix(".json")
                if not frozen.published(path, identity):
                    if target and rid in index:
                        distances, boxes = cached_layers(index[rid], r, cfg)
                        origin = "LD layer export"
                        extra = {}
                    else:
                        if extractor is None:
                            if frozen.backbone_hash(args.dino_repo_dir) != cfg["backbone_code"]:
                                raise ValueError("DINO implementation differs from the frozen checkpoint")
                            runtime = dict(cfg, layers=LAYERS, dino_repo_dir=str(args.dino_repo_dir),
                                           dino_weights=str(args.dino_weights))
                            print("Replaying missing layer distances with frozen DINO; no training.", flush=True)
                            extractor = frozen.FrozenDinoExtractor(runtime, device)
                        if first is None:
                            print(f"Missing B1 distances for {name}. Replay with the original snapshot.", flush=True)
                            first = first_bank(work, cfg, key, refs[name], extractor)
                        views, pixels = frozen.query_views(extractor, r)
                        boxes = frozen.normalized_boxes(pixels, r["native_size"])
                        b1 = patch_distances(views[:, :1], [0], first, cfg)
                        src = frozen.artifact_path(root, r, "source")
                        if not target and src.is_file():
                            archived = frozen.artifact_read(src, source["files"][rid])
                            if not np.array_equal(archived["boxes"], boxes):
                                raise ValueError(f"VisA crop mismatch: {rid}")
                            distance, residual = archived["distance"], archived["residual"]
                            origin = "B1 replay + frozen source"
                        else:
                            if not target:
                                print(f"VisA features missing for {rid}. Replaying the four original blocks.", flush=True)
                            if pools is None:
                                # core.bank_for would create an absent bank, so require both files first.
                                for filename in ("index.json", "coreset.npz"):
                                    paper.required(root / "banks" / name / filename)
                                pools = core.bank_for(root, cfg, key, refs[name], extractor)
                            residual, distance, _ = core.residual_views(views[:, 1:], pools, extractor.projection, cfg)
                            distance = distance.cpu().numpy()
                            origin = "frozen DINO replay"
                        distances = np.concatenate([b1, distance], axis=1)
                        extra = {}
                        if not target:
                            if model is None:
                                model, _ = frozen.load_selected(root, cfg, device)
                            extra["bonus"] = source_bonus(residual, boxes, cfg, decision, model, device)
                    frozen.atomic_npz(path, distances=distances, boxes=boxes, **extra)
                    frozen.immutable(meta, dict(identity=identity, sha=heat.sha256(path), origin=origin))
                saved = heat.read_json(meta)
                files[rid] = dict(sha=saved["sha"], origin=saved["origin"])
                print(f"[{len(files)}/{len(rows)}] {name} {rid} | {saved['origin']}", flush=True)
    finally:
        if extractor is not None:
            extractor.close()
    return files


def compute(args, cfg, decision, lock, lock_sha, cal, panel, identity):
    root, work = args.final_dir, args.work_dir
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("No visible CUDA GPU. Check GPU_ID (default 1).")
        print(f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')} / {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = False
    if heat.sha256(root / "references.json") != cfg["references_sha"]:
        raise ValueError("Changed reference selection")
    frozen.selection(root, cfg)
    index = load_layer_index(args.layer_report_dir, lock_sha)
    print(f"Reusable LD layer files for the panel: {sum(r['id'] in index for r in panel)}/{len(panel)}", flush=True)
    files = replay(args, cfg, decision, heat.read_json(root / "references.json"), cal + panel, index, identity)

    def read(row):
        data = frozen.artifact_read(work / "evidence" / (row["id"] + ".npz"), files[row["id"]]["sha"])
        visual = weighted_maps(data["distances"], data["boxes"], cfg, args.device)
        return visual, data.get("bonus")

    print("Calibrating on held-out VisA normals only", flush=True)
    states = thresholds(((row, comparisons(*read(row))) for row in cal), cfg, decision["thresholds"])
    # Publish the thresholds with the new prediction lock. Interrupted, unsealed
    # calibration may differ by a few ULPs if resumed on a different accelerator.
    heat.write_json(work / "thresholds.json", states)
    predictions, errors = {}, {}
    for row in panel:
        rid = row["id"]
        visual, _ = read(row)
        sealed = paper.locked_maps(root, rid, lock, cfg["eval_size"])
        errors[rid] = float(np.abs(visual["equal"] - sealed["full_hr"]).max())
        if errors[rid] > .005:
            raise ValueError(f"Equal-weight reconstruction differs from full_hr by {errors[rid]} for {rid}")
        maps = comparisons(visual, None, sealed)
        path = frozen.artifact_path(work, row, "predictions")
        frozen.atomic_npz(path, **maps)
        predictions[rid] = heat.sha256(path)
    result = dict(identity=identity, files=predictions, calibration=heat.sha256(work / "thresholds.json"),
                  evidence=files, reconstruction_errors=errors)
    frozen.immutable(work / "predictions_lock.json", result)
    return result


def run(args):
    work, root = args.work_dir, args.final_dir
    for parent in [root, args.ld_root, args.layer_report_dir]:
        if parent and (work.is_relative_to(parent) or parent.is_relative_to(work)):
            raise ValueError("WORK_DIR must be separate from the original data, baseline and layer export")
    cfg, decision, lock, lock_sha, targets = paper.locked_inputs(root, paper.PAPER_LOCK)
    if cfg["layers"] != LAYERS[1:] or cfg["dino_model_name"] != "dinov3_vitl16":
        raise ValueError("Expected official ViT-L/16 blocks 6, 12, 18, 24")
    if not 0 < args.sample_fraction <= 1:
        raise ValueError("Invalid sample fraction")
    cal_ids = set(cfg["calibration_ids"])
    cal = [r for r in heat.read_json(root / "manifest.json") if r["id"] in cal_ids]
    if (len(cal) != len(cal_ids) or len(cal) != decision["thresholds"]["full_hr"]["normal_images"]
            or any(r["dataset"] != "visa" or r["mask_path"] or r["partition"] != "train" for r in cal)):
        raise ValueError("Missing or invalid VisA normal CAL")
    print(f"Checking LD against {root / 'manifest.json'} (paper lock {lock_sha[:12]})", flush=True)
    panel, audit = select_panel(args.ld_root, targets, args.seed, args.structure_ids, args.appearance_ids)
    print(f"LD preflight passed: {audit['selected']} | seed={args.seed}", flush=True)
    if args.mode == "check":
        for row in panel:
            print(f"{row['kind']} | {row['category']} | {row['filename']} | {row['names']}", flush=True)
        return
    from build_ld_layer_weights_report import build_report
    code = ["ld_layer_weights.py", "tools/ld_layer_study.py", "build_ld_dino_layers.py",
            "build_coreset32_ld_report.py", "tools/prepare_ld_dataset.py", *core.CODE]
    plan = dict(protocol=PROTOCOL, parent_lock=lock_sha, panel=panel, selection=audit, weights=WEIGHTS,
                blocks=BLOCKS, code={p: heat.sha256(ROOT / p) for p in code})
    identity = dict(plan=heat.fingerprint(plan))
    config = work / "experiment.json"
    path = work / "predictions_lock.json"
    if args.mode == "report" and not (config.is_file() and path.is_file()):
        raise FileNotFoundError("Report mode requires completed predictions. No inference attempted.")
    if work.exists() and not config.exists() and any(work.iterdir()):
        raise ValueError("Choose an empty independent WORK_DIR")
    frozen.immutable(config, plan)
    print(f"Frozen sample before replay: {audit['selected']} | seed={args.seed} | {config}", flush=True)
    if path.exists():
        result = heat.read_json(path)
    else:
        result = compute(args, cfg, decision, lock, lock_sha, cal, panel, identity)
    if (result["identity"] != identity or set(result["files"]) != {r["id"] for r in panel}
            or result["calibration"] != heat.sha256(work / "thresholds.json")):
        raise ValueError("Pilot predictions or calibration belong to a different run")
    device = "cpu" if args.mode == "report" else args.device
    return build_report(work, cfg, panel, audit, result, heat.read_json(work / "thresholds.json"),
                        args.sample_fraction, args.max_side, device)


def arguments():
    p = ArgumentParser(description=__doc__)
    for key in ("work-dir", "final-dir", "ld-root", "dino-repo-dir", "dino-weights"):
        p.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--layer-report-dir", type=lambda s: Path(s).resolve())
    p.add_argument("--mode", choices=("run", "report", "check"), default="run")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-fraction", type=float, default=.1)
    p.add_argument("--max-side", type=int, default=1024)
    for key, default in (("structure", "2,6"), ("appearance", "0,3,4")):
        p.add_argument(f"--{key}-ids", type=lambda s: {int(x) for x in s.split(",")}, default=default)
    args = p.parse_args()
    if not 0 < args.sample_fraction <= 1 or args.max_side < 128:
        p.error("Expected 0 < SAMPLE_FRACTION <= 1 and MAX_SIDE >= 128")
    return args


if __name__ == "__main__":
    run(arguments())
