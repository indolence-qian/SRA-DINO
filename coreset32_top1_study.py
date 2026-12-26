"""Coreset32 shared calibration, hard and annealed top-1 residual readouts."""
from __future__ import annotations

from argparse import ArgumentParser, Namespace
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import re

import numpy as np
import torch

import build_coreset32_ld_report as final
import build_coreset32_direction_report as previous_report
import build_coreset32_top1_report as report
import coreset32_branch_ablation as base
import coreset32_branch_4090 as fast
import coreset32_direction_study as old
import coreset32_residual_experiment as core
import full_memory_residual_experiment as frozen
import render_four_dataset_heatmaps as heat
from tools import coreset32_top1 as trainer
from tools import coreset32_top1_cache as cache
from tools.text_ablation import evaluation_truth


GRID = (0., .01, .025, .05, .075, .1)
FIXED = .1
# ID -> label, raw direction bank, number of directions to average, paired control.
DESIGN = {
    "A0": ("均值基线", "A", 24, "AD"),
    "A1": ("Top-1 独立校准", "A", 1, "A0"),
    "A2": ("Top-1 统一校准", "A", 1, "A1"),
    "A3": ("Top-3 统一校准", "A", 3, "A0"),
    "A4": ("Top-5 统一校准", "A", 5, "A0"),
    "B0": ("同批均值基线", "B", 24, "BD"),
    "B1": ("直接训练 Top-1", "hard", 1, "B4"),
    "B2": ("渐进训练 Top-1", "anneal", 1, "B1"),
    "B3": ("直接训练后取均值", "hard", 24, "B0"),
    "B4": ("均值训练后取 Top-1", "B", 1, "B0"),
}
DISTANCE = {"AD": "A 视觉距离", "BD": "B 视觉距离"}
CHANNELS = [*DISTANCE, *(k+"_text" for k in DESIGN)]


def views(data):
    scores = data["scores"]
    previous = data.get("previous", scores[:, :25])
    return dict(A=previous[:, 1:], B=scores[:, 1:25], hard=scores[:, 25:49], anneal=scores[:, 49:73])


@torch.inference_mode()
def stitch(data, state, size):
    """The A1/A2 raw scores are identical. Only their normal calibration differs."""
    raw = views(data)
    previous = data.get("previous", data["scores"])
    channels = [previous[:, :1], data["scores"][:, :1]]
    pool = {}
    for key, (_, bank, k, _) in DESIGN.items():
        if (bank, k) not in pool:
            values = raw[bank]
            if k == 1:
                score = values.max(axis=1)
            else:
                ordered = np.ascontiguousarray(values.transpose(0, 2, 3, 1))
                if k < 24:
                    ordered = np.partition(ordered, -k, axis=-1)[..., -k:]
                    ordered.sort(axis=-1)
                score = ordered.mean(axis=-1)
            pool[bank, k] = torch.from_numpy(score)[None, :, None]
        calibration = state["independent" if key == "A1" else "shared"]
        calibrated = frozen.scores.apply_calibration(pool[bank, k], calibration)
        channels.append(calibrated[0].clamp_min(0).numpy())
    boxes = torch.from_numpy(data["boxes"])[None]
    merged = frozen.fuse_views(torch.from_numpy(np.concatenate(channels, axis=1))[None],
                                boxes, size, True, state["beta"])[0].numpy()
    if not np.isfinite(merged).all() or merged.min() < 0:
        raise ValueError("Invalid calibrated evidence")
    return dict(zip(CHANNELS, merged))


def mix(channels, key, strength):
    d = channels[key[0]+"D"]
    if strength == 0.:
        return d
    return d + strength*channels[key+"_text"]


def variants(best):
    """Keep a fixed-weight ablation even when validation prefers distance alone."""
    names = dict(DISTANCE)
    methods, selected = {}, {}
    for key, (title, _, _, _) in DESIGN.items():
        names[key+"_text"] = key+" 单分支 · "+title
        names[key] = key+" · "+title
        methods[key] = dict(arm=key, strength=FIXED)
        lam = best[key]
        if lam == 0:
            selected[key] = key[0]+"D"
        elif lam == FIXED:
            selected[key] = key
        else:
            selected[key] = key+"_val"
            methods[key+"_val"] = dict(arm=key, strength=lam)
            names[key+"_val"] = key+" · "+title+f" · λ={lam:g}"
    return names, methods, selected


def value(channels, method, state):
    if method in channels:
        return channels[method]
    info = state["methods"][method]
    return mix(channels, info["arm"], info["strength"])


def source_selection(work, cfg, decision, cal, val, lock, history, version):
    if (not cal or not val or any(r["dataset"] != "visa" or r["partition"] != split
            or (split == "train" and r["mask_path"]) for group, split in ((cal, "train"), (val, "val"))
            for r in group) or set(r["id"] for r in cal) != set(cfg["calibration_ids"])):
        raise ValueError("Thresholds and selection require the sealed VisA CAL and VAL splits")
    normal = [old.read(work, r, lock) for r in cal]
    from_mean = [dict(scores=item.get("previous", item["scores"][:, :25])) for item in normal]
    _, fitted = old.fit(from_mean, decision)
    size = cfg["selection_size"]
    state = dict(version=version, shared=decision["text_calibration"], independent=fitted["top1"],
                 beta=cfg["high_weight"], source_lock=heat.fingerprint(lock), epoch=decision["epoch"],
                 n_val=len(val), n_cal=len(cal), val_size=size, eval_size=cfg["eval_size"],
                 image_fpr=cfg["image_fpr"], pixel_fpr=cfg["pixel_fpr"], training=history,
                 grid=list(GRID), fixed=FIXED, design=DESIGN, sweep={}, best={})
    validation = {key: np.empty((len(val), size, size), dtype=np.float32) for key in CHANNELS}
    for i, row in enumerate(val):
        for name, scores in stitch(old.read(work, row, lock), state, size).items():
            validation[name][i] = scores
    masks = [evaluation_truth(r, size)[0] for r in val]
    categories = [r["category"] for r in val]
    distances = {}
    for key in DESIGN:
        sweep = []
        for strength in GRID:
            if not strength and key[0] in distances:
                point = distances[key[0]]
            else:
                scores = mix(validation, key, strength)
                point = trainer.quality(masks, scores, categories, cfg["pixel_fpr"])
                if not strength:
                    distances[key[0]] = point
            sweep.append(dict(strength=strength, **point))
        chosen = max(sweep, key=lambda v: (v["quality"], -v["strength"]))
        state["sweep"][key] = sweep
        state["best"][key] = chosen["strength"]
        print(f"VisA {key} best lambda={chosen['strength']:g} Q={chosen['quality']:.6f}")
    del validation
    state["names"], state["methods"], state["selected"] = variants(state["best"])
    peaks, pixels = ({k: [] for k in state["names"]} for _ in range(2))
    for item in normal:
        channels = stitch(item, state, cfg["eval_size"])
        for method in peaks:
            score = value(channels, method, state)
            peaks[method].append(float(score.max()))
            pixels[method].append(score.ravel()[::max(1, score.size//8192)].copy())
    state["thresholds"] = {}
    for method, maxima in peaks.items():
        sampled = np.concatenate(pixels[method])
        image = float(np.quantile(maxima, 1-cfg["image_fpr"], method="higher"))
        pixel = float(np.quantile(sampled, 1-cfg["pixel_fpr"], method="higher"))
        state["thresholds"][method] = dict(image=image, pixel=pixel,
            observed_cal_image_fpr=float(np.mean(np.array(maxima) > image)),
            observed_cal_pixel_fpr=float(np.mean(sampled > pixel)))
    return state


def seal(work, name, content=None):
    path, check = work / (name+".json"), work / (name+".sha.json")
    if content is not None:
        heat.write_json(path, content)
        frozen.immutable(check, dict(sha=heat.sha256(path)))
    if not check.is_file() or heat.read_json(check)["sha"] != heat.sha256(path):
        raise ValueError(f"Missing or changed {name}. Resume the original training run.")
    return heat.read_json(path)


def evaluate(args, rows, state, lock):
    size = state["eval_size"]
    cases, points = [], []
    for key, group in frozen.grouped(rows).items():
        name = "__".join(key)
        old_path = args.final_dir / "metrics" / (name+".json")
        prior = heat.read_json(old_path)
        masks_sha = {r["id"]: heat.sha256(r["mask_path"]) if r["mask_path"] else None for r in group}
        if prior["identity"] != dict(lock=final.PAPER_LOCK, masks=masks_sha):
            raise ValueError(f"Changed GT or parent evaluation {name}")
        ident = dict(source=heat.fingerprint(state), predictions=heat.fingerprint(lock), old=heat.sha256(old_path))
        folder = args.work_dir / "metrics" / name
        missing = [m for m in state["names"] if not (folder/(m+".json")).exists()]
        if missing or not (folder/"info.json").is_file():
            if args.mode == "report":
                raise FileNotFoundError("Incomplete target evaluation, resume PIPELINE_MODE=train")
            print(f"Evaluating {name}, {len(group)} images, {len(missing)} methods pending")
            masks = np.stack([evaluation_truth(r, size)[0] for r in group])
            labels = np.asarray([bool(r["mask_path"]) for r in group])
            channels = {m: np.empty(masks.shape, dtype=np.float32) for m in CHANNELS}
            info = []
            for i, row in enumerate(group):
                data = old.read(args.work_dir, row, lock)
                images = stitch(data, state, size)
                for k in channels:
                    channels[k][i] = images[k]
                info.append(report.case_info(row, masks[i], images, views(data), state, value))
            frozen.immutable(folder/"info.json", dict(identity=ident, cases=info))
            for method in missing:
                scores = value(channels, method, state)
                point, metrics = base.evaluate_method(group, masks, labels, scores, state["thresholds"][method],
                                                       method, prior)
                frozen.immutable(folder/(method+".json"), dict(identity=ident, point=point, cases=metrics))
                print(f"  {method} I-AUROC={point['I_AUROC']} P-AP={point['P_AP']}")
                del scores
            del channels, masks
        info = heat.read_json(folder/"info.json")
        if info["identity"] != ident or [c["id"] for c in info["cases"]] != [r["id"] for r in group]:
            raise ValueError(f"Stale evaluation {name}")
        for c in info["cases"]:
            c["metrics"] = {}
        for method in state["names"]:
            data = heat.read_json(folder/(method+".json"))
            if data["identity"] != ident or len(data["cases"]) != len(group):
                raise ValueError(f"Stale evaluation {name}/{method}")
            points.append(data["point"])
            for c, metric in zip(info["cases"], data["cases"]):
                c["metrics"][method] = metric
        cases.extend(info["cases"])
    return points, cases


def compute(args, cfg, decision, splits, rows, experiment, saved, device):
    work = args.work_dir
    train, val, cal = splits
    refs = heat.read_json(args.final_dir / "references.json")
    models = None
    if not (work / "source_decision.sha.json").exists():
        if args.mode == "report":
            raise FileNotFoundError("No source decision. Run PIPELINE_MODE=train first.")
        frozen.selection(args.final_dir, cfg)
        datasets, restored = cache.source_data(args, cfg, splits, refs, device)
        ident = dict(experiment=heat.fingerprint(experiment), recovered=restored)
        if (work / "training_info.sha.json").exists():
            history = seal(work, "training_info")
            if history["identity"] != ident:
                raise ValueError("Changed training features")
        else:
            states = frozen.prompt_bank(args.final_dir, cfg, device)
            print("Training two new VisA heads. DINO, CLIP and Coreset banks remain frozen.")
            info = trainer.fit(work, cfg, states, decision, datasets[0], datasets[1], ident,
                               device, args.train_workers)
            history = seal(work, "training_info", info)
        models = cache.load_models(args, cfg, history, device)
        identity = dict(experiment=heat.fingerprint(experiment), training=heat.fingerprint(history))

        def source_pending(pending):
            data = cache.Source(args, cfg, pending, datasets[0].restored)
            return cache.source_scores(data, models, decision, cfg, device)

        lock = cache.publish(args, val+cal, identity, saved, source_pending, "validation")
        selected = source_selection(work, cfg, decision, cal, val, lock, history, args.version)
        state = seal(work, "source_decision", selected)
    else:
        state = seal(work, "source_decision")
    if state["training"]["identity"]["experiment"] != heat.fingerprint(experiment):
        raise ValueError("Source decision belongs to a different experiment")
    identity = dict(experiment=heat.fingerprint(experiment), decision=heat.fingerprint(state))
    if not (work/"target_lock.json").exists():
        if args.mode == "report":
            raise FileNotFoundError("No prediction lock. Resume PIPELINE_MODE=train.")
        if models is None:
            models = cache.load_models(args, cfg, state["training"], device)
        print("VisA decisions sealed. Starting frozen target replay without reading target masks.")

    def target_pending(pending):
        return cache.target_scores(args, cfg, pending, refs, models, decision, device)

    lock = cache.publish(args, rows, identity, saved, target_pending, "target")
    return state, lock


def run(args):
    root, prior, work = args.final_dir.resolve(), args.directions_dir.resolve(), args.work_dir.resolve()
    if any(work == src or work in src.parents or src in work.parents for src in (root, prior)):
        raise ValueError("Use a separate WORK_DIR outside both input runs")
    if not re.fullmatch(r"[0-9]{8}_v(?!00)[0-9]{2}", args.version):
        raise ValueError("Expected YYYYMMDD_vNN")
    datetime.strptime(args.version[:8], "%Y%m%d")
    if not (1 <= args.max_batch <= 128 and 1 <= args.workers <= 32 and 0 <= args.train_workers <= 12
            and 1 <= args.query_chunk <= 32768 and 1 <= args.target_gib <= 24 and 1 <= args.reserve_gib <= 20
            and 64 <= args.max_side <= 2048):
        raise ValueError("Invalid GPU, loader or report parameters")
    cfg, decision, _, _, rows = final.locked_inputs(root, final.PAPER_LOCK)
    if cfg["code"] != {name: heat.sha256(frozen.REPO / name) for name in core.CODE}:
        raise ValueError("Published baseline code changed")
    if heat.sha256(root/"references.json") != cfg["references_sha"]:
        raise ValueError("Normal reference manifest changed")
    prompts = previous_report.prompt_metadata(cfg)
    all_rows = heat.read_json(root/"manifest.json")
    frozen.validate_rows(all_rows, cfg["calibration_ids"])
    splits = frozen.source_parts(all_rows, cfg["calibration_ids"])
    settings = Namespace(datasets=",".join(heat.TARGETS), categories="", seed=cfg["seed"],
                         sample_fraction=args.sample_fraction, limit_per_category=0)
    _, gallery, sampling = heat.select_samples(rows, settings)
    files = [__file__, cache.__file__, trainer.__file__, fast.__file__, fast.batches.__file__,
             fast.metrics.__file__, base.__file__, old.__file__, old.replay.__file__]
    identity = dict(version=args.version, name="coreset32_top1", parent=final.PAPER_LOCK,
                    config=heat.fingerprint(cfg), snapshot=decision["snapshot_sha"],
                    query_chunk=args.query_chunk, seed=cfg["seed"], epochs=cfg["epochs"], lr=cfg["lr"],
                    batch_size=cfg["batch_size"], train_images=len(splits[0]),
                    runtime={Path(f).name: heat.sha256(f) for f in files})
    record = work/"experiment.json"
    complete = (work/"target_lock.json").exists()
    if args.mode == "report" and not (work/"evaluation_lock.json").is_file():
        raise FileNotFoundError("No complete evaluation. Resume PIPELINE_MODE=train first.")
    if not record.exists() and work.exists() and any(work.iterdir()):
        raise ValueError("Use a new WORK_DIR for this study")
    previous = None
    if not complete:
        if args.mode != "train":
            raise FileNotFoundError("Cannot reproduce a report without locked predictions")
        # Do not switch to a historical cache that appeared halfway through a joint replay.
        if not record.exists() or heat.read_json(record)["previous"] is not None:
            previous = cache.previous(prior, decision, rows+splits[1]+splits[2])
        if not (work / "source_decision.sha.json").exists():
            frozen.selection(root, cfg)
            final.required(root / "text_bank.json")
        for key in frozen.grouped(rows):
            for name in ("index.json", "coreset.npz"):
                final.required(root / "banks" / "__".join(key) / name)
        final.required(args.dino_weights)
        if frozen.backbone_hash(args.dino_repo_dir) != cfg["backbone_code"]:
            raise ValueError("DINO implementation differs from the frozen run")
        identity.update(previous=heat.fingerprint(previous) if previous else None)
    else:
        identity.update(previous=heat.read_json(record)["previous"])
    frozen.immutable(record, identity)
    device = torch.device("cuda:0")
    rank_gpu = args.mode == "train" and not (work/"evaluation_lock.json").is_file()
    if not complete or rank_gpu:
        args.cap = fast.configure_gpu(args)
    state, lock = compute(args, cfg, decision, splits, rows, identity, previous, device)
    if not complete:
        fast.clean()
    with fast.accelerated() if rank_gpu else nullcontext():
        points, cases = evaluate(args, rows, state, lock)
    evaluation = dict(version=args.version, predictions=heat.fingerprint(lock),
                      points=heat.fingerprint(points), cases=heat.fingerprint(cases))
    frozen.immutable(work/"evaluation_lock.json", evaluation)

    def predict(row):
        data = old.read(work, row, lock)
        return stitch(data, state, cfg["eval_size"]), views(data)

    report.build(work, gallery, sampling, points, cases, state, prompts, predict, value,
                 args.max_side, identity, evaluation)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("final-dir", "directions-dir", "work-dir", "dino-repo-dir", "dino-weights"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--mode", choices=("train", "report"), default="train")
    parser.add_argument("--sample-fraction", type=float, default=.1)
    parser.add_argument("--max-side", type=int, default=384)
    parser.add_argument("--target-gib", type=float, default=15.)
    parser.add_argument("--reserve-gib", type=float, default=3.)
    parser.add_argument("--max-batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--train-workers", type=int, default=2)
    parser.add_argument("--query-chunk", type=int, default=8192)
    run(parser.parse_args())
