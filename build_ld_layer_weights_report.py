"""Offline paired LD report. Only reads sealed predictions of the pilot."""
from argparse import Namespace
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from build_patchcore_hr_report import csv_file
from build_ld_distance_vs_residual import render
import full_memory_residual_experiment as frozen
import render_four_dataset_heatmaps as heat
from tools.coreset32_cuda_metrics import corrected_metrics
from tools.ld_layer_study import BLOCKS, METHODS, WEIGHTS
from tools.patchcore_hr import image_diagnosis
from tools.text_ablation import evaluation_truth

TEMPLATE = Path(__file__).resolve().parent / "asset" / "ld_layer_weights.html"
ARCHIVE = "ld_layer_weights.zip"


def mean(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def details(values, mask, label, state, device):
    result = image_diagnosis(values, mask, label, state["image"], state["pixel"])
    point = corrected_metrics(mask[None], values[None], [label], state["pixel"], device)
    result.update({k: point[k] for k in ("P_AP", "P_AUROC", "PRO_exact")})
    result["peak_in_gt"] = bool(mask.flat[values.argmax()]) if mask.any() else None
    return result


def reference(name):
    return "dual_equal" if name.startswith("dual_") else "equal"


def summarize(panel, cases, masks, arrays, states, device):
    groups = [("dataset", "ld", list(range(len(panel))))]
    for field in ("kind", "category"):
        for key in sorted({r[field] for r in panel}):
            groups.append((field, key, [i for i, r in enumerate(panel) if r[field] == key]))
    summary = []
    for field, key, idx in groups:
        truth = np.stack([masks[i] for i in idx])
        labels = [panel[i]["label"] for i in idx]
        for name in METHODS:
            values = np.stack([arrays[i][name] for i in idx])
            point = corrected_metrics(truth, values, labels, states[name]["pixel"], device)
            records = [cases[i]["metrics"][name] for i in idx]
            count = Counter(r["outcome"] for r in records)
            changes = [r["delta_AP"] for r in records if r["delta_AP"] is not None]
            summary.append(dict(scope=field, group=key, method=name, **point,
                                **{k: count[k] for k in ("TP", "FN", "TN", "FP")},
                                mean_dice=mean(r["dice"] for r in records),
                                mean_AP=mean(r["P_AP"] for r in records),
                                mean_delta_AP=mean(changes), improved=sum(v > 1e-6 for v in changes),
                                degraded=sum(v < -1e-6 for v in changes), paired=len(changes),
                                empty_masks=sum(r["empty_anomaly_mask"] for r in records),
                                image_threshold=states[name]["image"]))
    return summary


def save_gt(stage, row, files):
    # Preserve small rectangular annotations when the overview mask is downsampled.
    with Image.open(row["image_path"]) as image:
        size = heat.thumbnail_size(image.size, 1600)
        marked = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(marked)
        for x0, y0, x1, y1 in row["bounds"]:
            draw.rectangle((x0 * size[0]/image.width, y0 * size[1]/image.height,
                            (x1-1) * size[0]/image.width, (y1-1) * size[1]/image.height),
                           outline="#ffca39", width=max(2, size[0] // 500))
    name = Path(files["original"]).with_name("boxes.jpg")
    marked.save(stage / name, quality=95)
    files["boxes"] = name.as_posix()


def build_report(work, cfg, panel, audit, lock, states, fraction, max_side, device):
    _, sample, sampling = heat.select_samples(panel, Namespace(datasets="ld", categories="",
                                            sample_fraction=fraction, limit_per_category=0))
    sampled = {r["id"] for r in sample}
    masks, arrays, cases, flat, selected = [], [], [], [], []
    size = cfg["eval_size"]
    print("Checking pilot predictions before reading evaluation masks", flush=True)
    for row in panel:
        rid = heat.component(row["id"])
        maps = frozen.artifact_read(frozen.artifact_path(work, row, "predictions"), lock["files"][rid])
        if set(maps) != set(METHODS) or any(v.shape != (size, size) for v in maps.values()):
            raise ValueError(f"Invalid predictions for {rid}")
        arrays.append(maps)
    reports = work / "reports"
    reports.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=reports) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        for row, maps in zip(panel, arrays):
            rid = row["id"]
            if row["mask_path"] and heat.sha256(row["mask_path"]) != row["mask_sha"]:
                raise ValueError(f"Changed box-derived GT: {rid}")
            mask = evaluation_truth(row, size)[0]
            masks.append(mask)
            metadata = {k: row[k] for k in ("id", "dataset", "category", "kind", "label", "filename", "capture")}
            metadata.update(classes=" / ".join(f"{i} {n}" for i, n in zip(row["class_ids"], row["names"])),
                            annotation_kind="bounding_box", in_gallery=rid in sampled,
                            origin=lock["evidence"][rid]["origin"], image_sha=row["image_sha"],
                            max_reconstruction_error=lock["reconstruction_errors"][rid])
            selected.append(metadata)
            metrics = {name: details(maps[name], mask, row["label"], states[name], device) for name in METHODS}
            for name, record in metrics.items():
                original = metrics[reference(name)]
                record.update(reference=reference(name), old_outcome=original["outcome"],
                              delta_AP=None if record["P_AP"] is None else record["P_AP"] - original["P_AP"])
                flat.append(dict(**metadata, method=name, **record))
            files = render(stage, row, mask, maps, states, max_side)
            save_gt(stage, row, files)
            cases.append(dict(**metadata, files=files, metrics=metrics))
            print(f"LD pilot {len(cases)}/{len(panel)}: {row['kind']} {rid}", flush=True)
        summary = summarize(panel, cases, masks, arrays, states, device)
        plan = heat.read_json(work / "experiment.json")
        data = dict(cases=cases, summary=summary, blocks=BLOCKS, weights=WEIGHTS, methods=METHODS,
                    selection=audit, sampling=sampling, thresholds=states,
                    parent_lock=plan["parent_lock"], prediction_lock=heat.sha256(work / "predictions_lock.json"),
                    image_fpr=cfg["image_fpr"], pixel_fpr=cfg["pixel_fpr"], high_weight=cfg["high_weight"],
                    max_error=max(lock["reconstruction_errors"].values()))
        heat.write_json(stage / "analysis.json", data)
        heat.write_json(stage / "sampling.json", dict(panel=audit, gallery=sampling))
        for name, rows in (("summary", summary), ("per_category", [r for r in summary if r["scope"] == "category"]),
                           ("per_image", flat), ("panel", selected)):
            csv_file(stage / (name + ".csv"), rows)
        template = TEMPLATE.read_text(encoding="utf-8")
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
        for filename, gallery in (("index.html", "false"), ("gallery.html", "true")):
            html = template.replace("__GALLERY__", gallery).replace("__DATA__", payload)
            (stage / filename).write_text(html, encoding="utf-8")
        heat.pack_assets(stage, ARCHIVE, {f for f in stage.rglob("*") if f.is_file()})
        n = 1
        while (reports / f"pilot_v{n}").exists():
            n += 1
        out = reports / f"pilot_v{n}"
        stage.rename(out)
    print(f"Offline HTML: {out / 'index.html'}\nDownload: {out / ARCHIVE}", flush=True)
    return out
