#!/usr/bin/env python3
"""Compare locked soft-matching T3 predictions with same-bank nearest residuals."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

import coreset_t3_hr_experiment as baseline
import render_four_dataset_heatmaps as heat
from patchcore_hr_experiment import immutable
from residual_text_experiment import calibrated_map
from tools.patchcore_hr import image_diagnosis
from tools.residual_text import fuse_views
from tools.residual_text_runtime import atomic_npz
from tools.text_ablation import corrected_metrics, evaluation_truth

PROTOCOL = "coreset_t3_matching_ablation_v1"
METHODS = ("soft", "nearest")


def nearest_residual(query, bank, chunk):
    query = normalize(query.float(), dim=-1)
    bank = normalize(bank.float(), dim=-1)
    return torch.cat([patches - bank[(patches @ bank.T).argmax(dim=-1)] for patches in query.split(chunk)])


@torch.inference_mode()
def nearest_map(views, boxes, bank, model, cfg):
    side = cfg["image_size"] // cfg["patch_size"]
    layers = len(cfg["layers"])
    if tuple(views.shape) != (5, layers, side**2, cfg["input_dim"]):
        raise ValueError("Expected the original five-view geometry")
    features = torch.empty((5, layers, cfg["feature_dim"], side, side), device=views.device)
    for layer in range(layers):
        for scale, indices in (("global", [0]), ("local", [1, 2, 3, 4])):
            queries = views[indices, layer].reshape(-1, cfg["input_dim"])
            residual = nearest_residual(queries, bank[f"{scale}_{layer}"], cfg["query_chunk"])
            projected = (residual @ model.extractor.projection).reshape(len(indices), side, side, cfg["feature_dim"])
            features[indices, layer] = projected.permute(0, 3, 1, 2)
    batch = {"residual": features[None], "boxes": torch.as_tensor(boxes, device=views.device)[None]}
    maps = calibrated_map(model.text, "text", batch, model.rms, "HR", model.calibration).clamp_min(0.)
    return fuse_views(maps, batch["boxes"], cfg["eval_size"], True, cfg["high_weight"])[0, 0].cpu().numpy()


def baseline_inputs(root):
    cfg, state, eval_lock, _, _ = baseline.evaluation_context(root)
    cal_lock = heat.read_json(baseline.seal_path(root, "cal"))
    groups = baseline.groups_for(root, "cal")
    if (cal_lock["fingerprint"] != heat.fingerprint(cfg) or cal_lock["threshold_sha"] is not None or
            set(cal_lock["scores"]) != {r["id"] for rows in groups.values() for r in rows} or
            set(cal_lock["banks"]) != {"__".join(key) for key in groups} or
            len(cal_lock["scores"]) != state["normal_images"]):
        raise ValueError("Expected the original completed VisA calibration lock")
    return cfg, state, {"cal": cal_lock, "eval": eval_lock}


def baseline_hashes(root):
    return {name: heat.sha256(root / name) for name in ("config.json", "thresholds.json", "cal/locked.json", "eval/locked.json")}


def validate_output(root, soft_root, soft_cfg):
    baseline.separate_output(root, soft_root, Path(soft_cfg["t3"]["prompt_bank"]).resolve().parent,
                             Path(soft_cfg["dino_repo_dir"]).resolve())
    if (root / "config.json").exists() and heat.read_json(root / "config.json").get("protocol") != PROTOCOL:
        raise ValueError("WORK_DIR belongs to another experiment")


def prepare(root, soft_root, shards):
    soft_cfg, _, _ = baseline_inputs(soft_root)
    validate_output(root, soft_root, soft_cfg)
    if shards < 1:
        raise ValueError("Expected at least one shard")
    immutable(root / "config.json", dict(protocol=PROTOCOL, soft_root=str(soft_root), inputs=baseline_hashes(soft_root),
        inference_code=heat.sha256(__file__), shards=shards, torch_version=str(torch.__version__), numpy_version=np.__version__))


def context(root):
    cfg = heat.read_json(root / "config.json")
    if cfg["protocol"] != PROTOCOL or cfg["inference_code"] != heat.sha256(__file__):
        raise ValueError("Expected this matching ablation and its original inference code")
    soft_root = Path(cfg["soft_root"])
    if baseline_hashes(soft_root) != cfg["inputs"]:
        raise ValueError("The locked soft run changed")
    soft_cfg, soft_state, soft_locks = baseline_inputs(soft_root)
    validate_output(root, soft_root, soft_cfg)
    return cfg, soft_root, soft_cfg, soft_state, soft_locks


def audited_bank(soft_root, soft_lock, key):
    path = baseline.bank_path(soft_root, key)
    sidecar = path.with_suffix(".json")
    if heat.sha256(sidecar) != soft_lock["banks"]["__".join(key)]:
        raise ValueError(f"Changed soft-run Coreset metadata: {sidecar}")
    return path, heat.read_json(sidecar)


def prediction_hash(path, fingerprint):
    meta = heat.read_json(path.with_suffix(".json"))
    if meta["fingerprint"] != fingerprint or heat.sha256(path) != meta["sha"]:
        raise ValueError(f"Changed nearest prediction: {path}")
    return meta["sha"]


def predict(root, partition, shard, device):
    cfg, soft_root, soft_cfg, _, locks = context(root)
    if not 0 <= shard < cfg["shards"]:
        raise ValueError("Invalid shard")
    if partition == "eval":
        nearest_thresholds(root, cfg)
    fingerprint = heat.fingerprint(cfg)
    groups = baseline.groups_for(soft_root, partition)
    model = None
    try:
        for index, (key, rows) in enumerate(groups.items()):
            if partition == "eval" and index % cfg["shards"] != shard:
                continue
            bank_path, bank_meta = audited_bank(soft_root, locks[partition], key)
            pending = []
            for row in rows:
                path = baseline.score_path(root, partition, row)
                if path.with_suffix(".json").exists():
                    prediction_hash(path, fingerprint)
                else:
                    pending.append(row)
            if not pending:
                continue
            if baseline.seal_path(root, partition).exists():
                raise ValueError("Cannot replace a sealed prediction")
            arrays = baseline.read_npz(bank_path, bank_meta["sha"])
            bank = {name: torch.as_tensor(values, device=device) for name, values in arrays.items() if "_indices_" not in name}
            model = model or baseline.Inference(soft_cfg, device)
            for count, row in enumerate(pending, 1):
                views, boxes = model.views(row)
                values = nearest_map(views, boxes, bank, model, soft_cfg)
                if values.shape != (soft_cfg["eval_size"],)*2 or not np.isfinite(values).all():
                    raise ValueError(f"Invalid nearest-T3 prediction: {row['id']}")
                path = baseline.score_path(root, partition, row)
                atomic_npz(path, score=values.astype(np.float32, copy=False))
                immutable(path.with_suffix(".json"), dict(fingerprint=fingerprint, sha=heat.sha256(path)))
                if count == 1 or count % 10 == 0 or count == len(pending):
                    print(f"Nearest T3 {partition}/{key[0]}/{key[1]}: {count}/{len(pending)}", flush=True)
    finally:
        if model is not None:
            model.extractor.close()


def lock(root, partition):
    cfg, soft_root, _, _, locks = context(root)
    fingerprint = heat.fingerprint(cfg)
    threshold_sha = None
    if partition == "eval":
        nearest_thresholds(root, cfg)
        threshold_sha = heat.sha256(root / "thresholds.json")
    scores = {row["id"]: prediction_hash(baseline.score_path(root, partition, row), fingerprint)
              for rows in baseline.groups_for(soft_root, partition).values() for row in rows}
    result = dict(fingerprint=fingerprint, banks=locks[partition]["banks"], scores=scores, threshold_sha=threshold_sha)
    immutable(baseline.seal_path(root, partition), result)
    return result


def nearest_thresholds(root, cfg):
    state = heat.read_json(root / "thresholds.json")
    if state["fingerprint"] != heat.fingerprint(cfg) or state["cal_lock_sha"] != heat.sha256(baseline.seal_path(root, "cal")):
        raise ValueError("Changed nearest-T3 calibration")
    return state


def calibrate(root, device):
    cfg, soft_root, soft_cfg, _, _ = context(root)
    if (root / "thresholds.json").exists():
        nearest_thresholds(root, cfg)
        return
    predict(root, "cal", 0, device)
    sealed = lock(root, "cal")
    maxima, samples = [], []
    for rows in baseline.groups_for(soft_root, "cal").values():
        for row in rows:
            values = baseline.score_map(baseline.score_path(root, "cal", row), sealed["scores"][row["id"]], soft_cfg["eval_size"])
            maxima.append(float(values.max()))
            samples.append(values.ravel()[::max(1, values.size//8192)])
    pixels = np.concatenate(samples)
    image = float(np.quantile(maxima, 1-soft_cfg["image_fpr"], method="higher"))
    pixel = float(np.quantile(pixels, 1-soft_cfg["pixel_fpr"], method="higher"))
    immutable(root / "thresholds.json", dict(image=image, pixel=pixel, normal_images=len(maxima),
        observed_cal_image_fpr=float(np.mean(np.array(maxima) > image)),
        display_scale=max(1e-6, float(np.quantile(pixels, .75)-np.quantile(pixels, .25))),
        fingerprint=heat.fingerprint(cfg), cal_lock_sha=heat.sha256(baseline.seal_path(root, "cal"))))
    print(f"Nearest T3 CAL: {len(maxima)} original VisA normal images, image={image:.6g}, pixel={pixel:.6g}", flush=True)


def evaluation_inputs(root):
    cfg, soft_root, soft_cfg, soft_state, locks = context(root)
    lock_path = baseline.seal_path(root, "eval")
    hard_lock = heat.read_json(lock_path)
    if (hard_lock["fingerprint"] != heat.fingerprint(cfg) or hard_lock["banks"] != locks["eval"]["banks"] or
            hard_lock["threshold_sha"] != heat.sha256(root / "thresholds.json") or
            set(hard_lock["scores"]) != set(locks["eval"]["scores"])):
        raise ValueError("Lock both matched target prediction sets before reading GT")
    states = dict(soft=soft_state, nearest=nearest_thresholds(root, cfg))
    archives = dict(soft=(soft_root, locks["eval"]), nearest=(root, hard_lock))
    return cfg, soft_cfg, states, archives, heat.sha256(lock_path)


def mask_hashes(rows):
    return {row["id"]: heat.sha256(row["mask_path"]) if row["mask_path"] else None for row in rows}


def metrics(rows, masks, labels, archive, state, side, bank):
    root, sealed = archive
    maps = np.stack([baseline.score_map(baseline.score_path(root, "eval", row), sealed["scores"][row["id"]], side) for row in rows])
    point = corrected_metrics(masks, maps, labels, state["pixel"])
    if not masks.any():
        point["F1_best"] = None
    cases = {row["id"]: image_diagnosis(values, truth, bool(label), state["image"], state["pixel"])
             for row, values, truth, label in zip(rows, maps, masks, labels)}
    counts = {outcome: sum(p["outcome"] == outcome for p in cases.values()) for outcome in ("TP", "TN", "FP", "FN")}
    dice = [p["dice"] for p in cases.values() if p["dice"] is not None]
    normal, abnormal = int((~labels).sum()), int(labels.sum())
    point.update(dataset=rows[0]["dataset"], category=rows[0]["category"], normal_images=normal, abnormal_images=abnormal,
                 normal_references=len(bank["references"]), bank_vectors=sum(p["selected"] for p in bank["pools"]),
                 image_FPR=counts["FP"]/normal if normal else None, image_recall=counts["TP"]/abnormal if abnormal else None,
                 mean_dice=float(np.mean(dice)) if dice else None, empty_masks=sum(p["empty_anomaly_mask"] for p in cases.values()),
                 annotation_kind="bounding_box" if rows[0]["dataset"] == "ld" else "as_provided_mask", **counts)
    return dict(point=point, cases=cases)


def evaluate(root, shard):
    cfg, soft_cfg, states, archives, lock_sha = evaluation_inputs(root)
    if not 0 <= shard < cfg["shards"]:
        raise ValueError("Invalid shard")
    soft_root, soft_lock = archives["soft"]
    for index, (key, rows) in enumerate(baseline.groups_for(soft_root, "eval").items()):
        if index % cfg["shards"] != shard:
            continue
        name = "__".join(key) + ".json"
        output = root / "metrics" / name
        hashes = mask_hashes(rows)
        identity = dict(lock_sha=lock_sha, masks=hashes)
        if output.exists():
            if heat.read_json(output)["identity"] != identity:
                raise ValueError(f"Changed evaluation inputs: {key}")
            continue
        _, bank = audited_bank(soft_root, soft_lock, key)
        masks = np.stack([evaluation_truth(row, soft_cfg["eval_size"])[0] for row in rows])
        labels = np.array([bool(row["mask_path"]) for row in rows])
        results = {}
        old_metrics = soft_root / "metrics" / name
        if old_metrics.exists():
            prior = heat.read_json(old_metrics)
            expected = dict(lock_sha=cfg["inputs"]["eval/locked.json"], masks=hashes)
            if prior["identity"] != expected or set(prior["cases"]) != set(hashes):
                raise ValueError(f"Soft metrics mismatch locked predictions/masks: {key}")
            results["soft"] = {k: prior[k] for k in ("point", "cases")}
        for method in METHODS:
            if method not in results:
                results[method] = metrics(rows, masks, labels, archives[method], states[method], soft_cfg["eval_size"], bank)
        immutable(output, dict(identity=identity, results=results))
        print(f"Compared {key}: {len(rows)} matched test images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "prepare", "calibrate", "predict", "lock", "evaluate", "report"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--soft-work-dir", type=Path, default=Path("checkpoint/coreset_t3_hr_v1"))
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sample-fraction", type=float, default=.1)
    args = parser.parse_args()
    root, soft_root = args.work_dir.resolve(), args.soft_work_dir.resolve()
    if args.stage == "preflight":
        if (root / "config.json").exists():
            context(root)
        else:
            validate_output(root, soft_root, baseline_inputs(soft_root)[0])
    elif args.stage == "prepare":
        prepare(root, soft_root, args.shards)
    elif args.stage == "calibrate":
        calibrate(root, torch.device(args.device))
    elif args.stage == "predict":
        predict(root, "eval", args.shard, torch.device(args.device))
    elif args.stage == "lock":
        lock(root, "eval")
        print("Both matched prediction sets locked before GT evaluation.", flush=True)
    elif args.stage == "evaluate":
        evaluate(root, args.shard)
    else:
        from build_coreset_t3_matching_report import build_report
        build_report(root, args.sample_fraction)


if __name__ == "__main__":
    main()
