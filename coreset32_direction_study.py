"""Patch-wise selection of frozen text residual directions on Coreset32."""
from __future__ import annotations

import re
from argparse import ArgumentParser, Namespace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import build_coreset32_direction_report as report
import build_coreset32_ld_report as final
import coreset32_branch_4090 as fast
import coreset32_branch_ablation as base
import coreset32_residual_experiment as core
import full_memory_residual_experiment as frozen
import render_four_dataset_heatmaps as heat
from tools import coreset32_direction_replay as replay
from tools.text_ablation import evaluation_truth


ARMS = {"mean": "24 方向均值", "top1": "Top-1", "top3": "Top-3",
        "top5": "Top-5", "softmax": "注意力加权"}
NAMES = {"distance": "封存视觉距离", "fusion": "封存原融合", "replay_d": "同批视觉距离",
         **{k: f"{v}融合" for k, v in ARMS.items()},
         **{k+"_text": f"{v} · 仅双残差" for k, v in ARMS.items()}}
CHANNELS = ["replay_d", *(a+"_text" for a in ARMS)]


def aggregate(raw, temperature):
    """Per patch, use signed dot products across the 24 paired directions."""
    if (raw.ndim != 4 or raw.shape[:2] != (5, 24) or not np.isfinite(raw).all()
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Expected finite [5,24,H,W] direction scores and positive temperature")
    # Move pairs to a contiguous last axis for partition, sorting and reductions.
    scores = np.ascontiguousarray(raw.transpose(0, 2, 3, 1))
    best = np.partition(scores, -5, axis=-1)[..., -5:]
    best.sort(axis=-1)
    weights = replay.attention(scores, temperature)
    return dict(mean=scores.mean(axis=-1), top1=best[..., -1],
                top3=best[..., -3:].mean(axis=-1), top5=best.mean(axis=-1),
                softmax=(scores * weights).sum(axis=-1))


def read(work, row, lock):
    path = frozen.artifact_path(work, row, "patches")
    return frozen.artifact_read(path, lock["files"][row["id"]])


def fit(cal_data, decision):
    """Temperature and robust normal baselines from VisA CAL only."""
    spread = [np.std(d["scores"][:, 1:], axis=1).ravel() for d in cal_data]
    temperature = max(float(np.median(np.concatenate(spread))), 1e-6)
    pools = {a: [[], []] for a in ARMS if a != "mean"}
    for data in cal_data:
        views = aggregate(data["scores"][:, 1:], temperature)
        for arm, regions in pools.items():
            for i, values in enumerate(views[arm]):
                regions[int(i > 0)].append(values.ravel()[::max(1, values.size//256)])
    # Keep the historical mean readout on its own sealed calibration.
    calibration = {"mean": decision["text_calibration"]}
    for arm, regions in pools.items():
        center, scale = [], []
        for samples in regions:
            q1, q3, q95 = np.quantile(np.concatenate(samples), [.25, .75, .95])
            center.append(max(0., float(q95)))
            scale.append(max(float(q3-q1), 1e-4))
        calibration[arm] = dict(center=[center], scale=[scale])
    return temperature, calibration


@torch.inference_mode()
def stitch(data, source, size):
    raw = data["scores"][:, 1:]
    views = aggregate(raw, source["temperature"])
    channels = [torch.from_numpy(data["scores"][:, :1])]
    for arm in ARMS:
        score = torch.from_numpy(views[arm])[None, :, None]
        normalized = frozen.scores.apply_calibration(score, source["calibration"][arm])
        channels.append(normalized[0].clamp_min(0))
    # Clip per view. Once the increment is positive, Hann stitching is linear.
    maps = frozen.fuse_views(torch.cat(channels, 1)[None], torch.from_numpy(data["boxes"])[None],
                             size, True, source["beta"])[0].numpy()
    if not np.isfinite(maps).all() or maps.min() < 0:
        raise ValueError("Invalid distance or calibrated increment")
    result = dict(zip(CHANNELS, maps))
    for arm in ARMS:
        result[arm] = result["replay_d"] + source["strength"]*result[arm+"_text"]
    return result, raw[0].argmax(axis=0).astype(np.uint8)


def thresholds(normal, cfg, decision, source):
    limits = {m: decision["thresholds"][old] for m, old in base.OFFICIAL.items()}
    peaks, pixels = ({m: [] for m in NAMES if m not in base.OFFICIAL} for _ in range(2))
    for data in normal:
        for method, values in stitch(data, source, cfg["eval_size"])[0].items():
            peaks[method].append(float(values.max()))
            pixels[method].append(values.ravel()[::max(1, values.size//8192)].copy())
    for method in peaks:
        samples = np.concatenate(pixels[method])
        maxima = np.array(peaks[method])
        image = float(np.quantile(maxima, 1-cfg["image_fpr"], method="higher"))
        pixel = float(np.quantile(samples, 1-cfg["pixel_fpr"], method="higher"))
        limits[method] = dict(image=image, pixel=pixel, normal_images=len(normal),
                              observed_cal_image_fpr=float(np.mean(maxima > image)),
                              observed_cal_pixel_fpr=float(np.mean(samples > pixel)))
    return limits


def calibrate(args, cfg, decision, val, cal, lock):
    work = args.work_dir
    path = work / "source_decision.json"
    seal = work / "source_decision_lock.json"
    lock_sha = heat.fingerprint(lock)
    if path.exists():
        saved = heat.read_json(path)
        if saved["branch_lock"] != lock_sha or saved["version"] != args.version:
            raise ValueError("Wrong direction cache or experiment version")
        if args.mode == "report" and not seal.exists():
            raise FileNotFoundError("Missing source seal. Resume with PIPELINE_MODE=run.")
        frozen.immutable(seal, dict(sha=heat.sha256(path)))
        return saved
    if args.mode == "report":
        raise FileNotFoundError("Missing source decision. Resume with PIPELINE_MODE=run.")
    print(f"VisA source only: {len(cal)} normal CAL, {len(val)} VAL")
    for rows, part in ((cal, "train"), (val, "val")):
        for row in rows:
            if row["dataset"] != "visa" or row["partition"] != part or (part == "train" and row["mask_path"]):
                raise ValueError("Use only normal VisA CAL and held-out VisA VAL")
            frozen.unchanged(row, masks=True)
    normal = [read(work, row, lock) for row in cal]
    temperature, calibration = fit(normal, decision)
    size = cfg["selection_size"]
    source = dict(version=args.version, original_lock=final.PAPER_LOCK, branch_lock=lock_sha,
                  snapshot=decision["snapshot_sha"], epoch=decision["epoch"], beta=cfg["high_weight"],
                  strength=decision["text_strength"], temperature=temperature, calibration=calibration,
                  val_size=size, n_val=len(val), n_cal=len(cal), pixel_fpr=cfg["pixel_fpr"],
                  image_fpr=cfg["image_fpr"], val={})
    source["thresholds"] = thresholds(normal, cfg, decision, source)
    del normal
    validation = {a: [] for a in ARMS}
    for row in val:
        maps, _ = stitch(read(work, row, lock), source, size)
        for arm in ARMS:
            validation[arm].append(maps[arm])
    masks = [evaluation_truth(r, size)[0] for r in val]
    categories = [r["category"] for r in val]
    for arm in ARMS:
        point = frozen.scores.metric_point(masks, validation[arm], categories, cfg["pixel_fpr"])
        quality = frozen.quality(point)
        source["val"][arm] = dict(P_AP=point["P_AP"], PRO_exact=point["PRO_exact"], quality=quality)
        print(f"VisA VAL {arm}: quality={quality:.6f}")
    # Stable order keeps mean on an exact tie. Never select on target results.
    source["selected"] = max(ARMS, key=lambda a: source["val"][a]["quality"])
    frozen.immutable(path, source)
    frozen.immutable(seal, dict(sha=heat.sha256(path)))
    return source


def target(args, row, original, lock, source, size):
    data = read(args.work_dir, row, lock)
    maps, winner = stitch(data, source, size)
    sealed = final.locked_maps(args.final_dir, row["id"], original, size)
    maps.update({m: sealed[key] for m, key in base.OFFICIAL.items()})
    return maps, winner, data["scores"][0, 1:]


def evaluate(args, rows, source, size, predict):
    points, cases = [], []
    for key, group in frozen.grouped(rows).items():
        name = "__".join(key)
        old_file = args.final_dir / "metrics" / f"{name}.json"
        old = heat.read_json(old_file)
        hashes = {r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r in group}
        if old["identity"] != dict(lock=final.PAPER_LOCK, masks=hashes):
            raise ValueError(f"Target GT or original evaluation changed for {key}")
        ident = dict(source=heat.fingerprint(source), original=heat.sha256(old_file))
        folder = args.work_dir / "metrics" / name
        missing = [m for m in NAMES if not (folder / (m+".json")).is_file()]
        if missing or not (folder / "shares.json").is_file():
            if args.mode == "report":
                raise FileNotFoundError(f"Incomplete metrics in {name}. Resume with PIPELINE_MODE=run.")
            print(f"Evaluating {name}: {len(group)} images, {len(missing)} methods remaining")
            masks = np.stack([evaluation_truth(r, size)[0] for r in group])
            labels = np.array([bool(r["mask_path"]) for r in group])
            # Store only independent channels for the current class. Derive one
            # fusion at a time so full-resolution memory stays bounded.
            arrays = {m: np.empty(masks.shape, np.float32) for m in (*base.OFFICIAL, *CHANNELS)}
            info = []
            for i, row in enumerate(group):
                maps, winner, _ = predict(row)
                for m in arrays:
                    arrays[m][i] = maps[m]
                info.append(report.case_info(row, maps, winner, masks[i], source, ARMS))
            frozen.immutable(folder / "shares.json", dict(identity=ident, cases=info))
            for method in missing:
                values = (arrays["replay_d"] + source["strength"]*arrays[method+"_text"]
                          if method in ARMS else arrays[method])
                point, results = base.evaluate_method(group, masks, labels, values,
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
    if not re.fullmatch(r"[0-9]{8}_v(?!00)[0-9]{2}", args.version):
        raise ValueError("Expected EXPERIMENT_VERSION=YYYYMMDD_vNN (01 to 99)")
    datetime.strptime(args.version[:8], "%Y%m%d")
    experiment = dict(name="coreset32_directions", version=args.version, parent=final.PAPER_LOCK)
    record = work / "experiment.json"
    if record.is_file():
        if heat.read_json(record) != experiment:
            raise ValueError("Version or experiment differs. Choose a new WORK_DIR.")
    elif args.mode == "report":
        raise FileNotFoundError("Missing experiment record. First run with PIPELINE_MODE=run.")
    elif work.exists() and any(work.iterdir()):
        raise ValueError("A new direction study requires an empty WORK_DIR.")
    if not (64 <= args.max_side <= 2048 and 1 <= args.max_batch <= 128 and 1 <= args.workers <= 32
            and 1 <= args.query_chunk <= 32768 and 1 <= args.target_gib <= 24 and 1 <= args.reserve_gib <= 20):
        raise ValueError("Invalid thumbnail size, batch, workers, chunk or GPU budget")
    cfg, decision, original, _, rows = final.locked_inputs(root, final.PAPER_LOCK)
    prompts = report.prompt_metadata(cfg)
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
        raise ValueError("Frozen scoring code differs from the sealed experiment")
    identity = dict(experiment_version=args.version, parent=final.PAPER_LOCK, source_lock=decision["source_lock"],
                    code=heat.sha256(__file__), replay=heat.sha256(replay.__file__),
                    evaluation=heat.sha256(base.__file__), methods=list(NAMES), runtime=runtime)
    if args.mode == "run":
        args.cap = fast.configure_gpu(args)
        frozen.immutable(record, experiment)
        print("Reusing sealed predictions. Missing per-direction outputs require frozen replay, no training.")
    lock = replay.cache(args, cfg, decision, rows+val+cal, refs, identity)
    if args.mode == "run":
        fast.clean()
    source = calibrate(args, cfg, decision, val, cal, lock)
    print(f"VisA selection locked: {source['selected']}, temperature={source['temperature']:.6g}")
    size = cfg["eval_size"]

    def predict(row):
        return target(args, row, original, lock, source, size)

    with fast.accelerated():
        points, cases = evaluate(args, rows, source, size, predict)
    evaluation = work / "evaluation_lock.json"
    if args.mode == "report" and not evaluation.exists():
        raise FileNotFoundError("Incomplete evaluation. Resume with PIPELINE_MODE=run.")
    frozen.immutable(evaluation, dict(**experiment, source=heat.fingerprint(source),
                                     points=heat.fingerprint(points), cases=heat.fingerprint(cases)))
    report.build(work, gallery, sampling, points, cases, source, NAMES, list(ARMS),
                 predict, size, args.max_side, prompts)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("final-dir", "work-dir", "dino-repo-dir", "dino-weights"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--mode", choices=("run", "report"), default="run")
    parser.add_argument("--sample-fraction", type=float, default=.1)
    parser.add_argument("--max-side", type=int, default=384)
    parser.add_argument("--target-gib", type=float, default=15.)
    parser.add_argument("--reserve-gib", type=float, default=3.)
    parser.add_argument("--max-batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--query-chunk", type=int, default=8192)
    run(parser.parse_args())
