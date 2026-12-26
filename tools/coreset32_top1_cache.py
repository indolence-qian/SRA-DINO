"""Read sealed parent features and publish versioned raw direction predictions."""
from __future__ import annotations

import numpy as np
import torch

import build_coreset32_ld_report as final
import coreset32_branch_4090 as fast
import coreset32_direction_study as old
import coreset32_residual_experiment as core
import full_memory_residual_experiment as frozen
import render_four_dataset_heatmaps as heat
from tools import coreset32_top1 as model


def previous(root, decision, rows):
    """Missing archives can be replayed, incompatible sealed inputs must fail."""
    path = root / "branch_lock.json"
    if not path.exists():
        print("Previous direction lock unavailable. Replaying A from the frozen mean head in the joint batch.")
        return None
    lock = heat.read_json(path)
    ident = lock["identity"]
    expected = dict(parent=final.PAPER_LOCK, source_lock=decision["source_lock"],
                    code=heat.sha256(old.__file__), replay=heat.sha256(old.replay.__file__),
                    cuda_driver=heat.sha256(fast.__file__), batched=heat.sha256(fast.batches.__file__),
                    direction_schema="core_distance_plus_24_raw_pairs_v1")
    if (any(ident.get(k) != v for k, v in expected.items()) or
            set(lock["files"]) != {r["id"] for r in rows}):
        raise ValueError("Direction cache belongs to another model, schema or manifest")
    selected = root / "source_decision.json"
    seal = root / "source_decision_lock.json"
    if seal.exists() and (not selected.exists() or heat.read_json(seal)["sha"] != heat.sha256(selected)):
        raise ValueError("Changed previous VisA decision")
    if selected.exists():
        state = heat.read_json(selected)
        if (state["branch_lock"] != heat.fingerprint(lock) or state["snapshot"] != decision["snapshot_sha"]
                or state["original_lock"] != final.PAPER_LOCK or state["version"] != ident["experiment_version"]):
            raise ValueError("Previous direction provenance differs")
    missing = [r for r in rows if not frozen.artifact_path(root, r, "patches").is_file()]
    if missing:
        print(f"{len(missing)} previous direction records missing. Replaying all A controls with the frozen head.")
        return None
    print(f"Reusing previous directions for A: {ident['experiment_version']} ({len(rows)} images)")
    return lock


def extractor(args, cfg, device):
    if frozen.backbone_hash(args.dino_repo_dir) != cfg["backbone_code"]:
        raise ValueError("DINO code differs from the frozen baseline")
    runtime = dict(cfg, dino_repo_dir=str(args.dino_repo_dir), dino_weights=str(args.dino_weights))
    return frozen.FrozenDinoExtractor(runtime, device)


def banks(args, cfg, key, refs, tower):
    name = "__".join(key)
    for filename in ("index.json", "coreset.npz"):
        final.required(args.final_dir / "banks" / name / filename)
    return core.bank_for(args.final_dir, cfg, key, refs[name], tower)


class Source(frozen.SourceData):
    """Route only absent source features to a separate local recovery directory."""
    def __init__(self, args, cfg, rows, restored):
        super().__init__(args.final_dir, cfg, rows)
        self.recovered = frozen.SourceData(args.work_dir, cfg, [])
        self.recovered.rows = rows
        self.restored = restored

    def __getitem__(self, i):
        if self.rows[i]["id"] in self.restored:
            return self.recovered[i]
        return super().__getitem__(i)


def source_data(args, cfg, splits, refs, device):
    source = heat.read_json(args.final_dir / "source_lock.json")
    rows = [r for split in splits for r in split]
    if (source["identity"] != dict(config=heat.fingerprint(cfg), decision=None)
            or set(source["files"]) != {r["id"] for r in rows}):
        raise ValueError("Incompatible VisA source feature manifest")
    missing, restored = [], {}
    record = args.work_dir / "feature_manifest.json"
    prior = heat.read_json(record) if record.exists() else {}
    print(f"Checking SHA256 of {len(rows)} VisA source records")
    for row in rows:
        path = frozen.artifact_path(args.final_dir, row, "source")
        rid = row["id"]
        local = frozen.artifact_path(args.work_dir, row, "source")
        if rid in prior or local.with_suffix(".json").exists():
            if not frozen.published(local, source["identity"]):
                raise ValueError(f"Missing recovered VisA feature {rid}")
            restored[rid] = heat.sha256(local)
        elif not path.is_file():
            missing.append(row)
        elif heat.sha256(path) != source["files"][rid]:
            raise ValueError(f"Changed sealed VisA feature {rid}")
    if missing:
        print(f"Recomputing {len(missing)} missing VisA residuals with frozen DINO and sealed banks.")
        tower = extractor(args, cfg, device)
        try:
            for key, group in frozen.grouped(missing).items():
                pools = banks(args, cfg, key, refs, tower)
                for row in group:
                    feats, boxes = frozen.query_views(tower, row)
                    residual, dist, four = core.residual_views(feats, pools, tower.projection, cfg)
                    path = frozen.artifact_path(args.work_dir, row, "source")
                    frozen.atomic_npz(path, residual=residual.cpu().numpy(), distance=dist.cpu().numpy(),
                                      four_distance=four.cpu().numpy(), pixel_boxes=np.asarray(boxes, np.int32),
                                      boxes=frozen.normalized_boxes(boxes, row["native_size"]))
                    restored[row["id"]] = heat.sha256(path)
                    frozen.immutable(path.with_suffix(".json"), dict(identity=source["identity"],
                                                                     sha=restored[row["id"]]))
                del pools
        finally:
            tower.close()
    frozen.immutable(record, restored)
    return [Source(args, cfg, split, restored) for split in splits], heat.fingerprint(restored)


def load_models(args, cfg, info, device):
    original, _ = frozen.load_selected(args.final_dir, cfg, device)
    models = [original]
    states = frozen.prompt_bank(args.final_dir, cfg, device)
    for name, head in model.heads(cfg, states, device).items():
        path = args.work_dir / "training" / (name + ".pt")
        if heat.sha256(path) != info["snapshots"][name]["sha"]:
            raise ValueError(f"Changed snapshot {name}")
        head.load_state_dict(frozen.read_torch(path)["state"])
        models.append(head.eval().requires_grad_(False))
    return models


@torch.inference_mode()
def source_scores(dataset, models, decision, cfg, device):
    scale = torch.tensor(decision["rms"], dtype=torch.float32, device=device)
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False)
    i = 0
    for batch in loader:
        raw = model.all_heads(models, {"residual": batch["residual"].to(device)}, scale)
        out = torch.cat([batch["distance"].mean(2, keepdim=True), raw.cpu()], dim=2).numpy()
        for values, boxes in zip(out, batch["boxes"].numpy()):
            yield dataset.rows[i], dict(scores=values, boxes=boxes)
            i += 1


def target_scores(args, cfg, rows, refs, models, decision, device):
    if not rows:
        return
    print("One joint DINO pass for B0, Hard Top-1 and Soft-to-Hard. A controls use cached scores when available.")
    planner = fast.Planner(args.target_gib, args.max_batch)
    tower = extractor(args, cfg, device)
    try:
        with model.joint_readout():
            for key, group in frozen.grouped(rows).items():
                pools = banks(args, cfg, key, refs, tower)
                for row, values, _ in fast.predict_group(group, args, tower, models, pools,
                                                          decision, planner, args.cap):
                    yield row, values
                del pools
    finally:
        tower.close()
    print(f"GPU 0 joint DINO active peak {planner.high:.2f} GiB")


def publish(args, rows, identity, cache, generate, stage):
    """Never read target annotations here. All heads share the same query and banks."""
    work = args.work_dir
    record = work / (stage + "_lock.json")
    if record.exists():
        lock = heat.read_json(record)
        if lock["identity"] != identity or set(lock["files"]) != {r["id"] for r in rows}:
            raise ValueError(f"Stale {stage} lock")
        return lock
    if args.mode != "train":
        raise FileNotFoundError(f"Missing {stage} predictions. Resume PIPELINE_MODE=train.")
    paths = {r["id"]: frozen.artifact_path(work, r, "patches") for r in rows}
    pending = [r for r in rows if not frozen.published(paths[r["id"]], identity)]
    print(f"{stage}: {len(pending)}/{len(rows)} pending")
    if pending:
        for row, data in generate(pending):
            path = paths[row["id"]]
            scores, boxes = data["scores"], data["boxes"]
            if scores.shape[:2] != (5, 73) or not np.isfinite(scores).all() or boxes.shape != (5, 4):
                raise ValueError(f"Invalid joint prediction {path}")
            if cache is not None:
                a = old.read(args.directions_dir, row, cache)
                if (a["scores"].shape != scores[:, :25].shape or not np.isfinite(a["scores"]).all()
                        or not np.array_equal(a["boxes"], boxes)):
                    raise ValueError("Historical A and joint B views differ")
                data["previous"] = a["scores"]
            frozen.atomic_npz(path, **data)
            frozen.immutable(path.with_suffix(".json"), dict(identity=identity, sha=heat.sha256(path)))
    files = {rid: heat.read_json(path.with_suffix(".json"))["sha"] for rid, path in paths.items()}
    lock = dict(identity=identity, files=files)
    frozen.immutable(record, lock)
    return lock
