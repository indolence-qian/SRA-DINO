"""Lightweight, self-contained report for frozen branch experiments."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import label

import build_coreset_t3_hr_report as summaries
import render_four_dataset_heatmaps as heat
from build_patchcore_hr_report import csv_file
from tools.residual_text_runtime import unchanged
from tools.text_ablation import evaluation_truth


TEMPLATE = Path(__file__).resolve().parent / "asset" / "coreset32_branch_ablation.html"
ARCHIVE = "coreset32_branch_ablation.zip"


def terms(maps):
    d, f = maps["distance"], maps["fusion"]
    return d, np.maximum(f-d, 0)


def contribution(maps, truth, threshold):
    """Mass fractions, not average fractions. All peak terms use F's argmax."""
    d, a = terms(maps)
    f = maps["fusion"]
    peak = np.unravel_index(f.argmax(), f.shape)
    components, _ = label(truth, structure=np.ones((3, 3)))
    small = (components > 0) & (np.bincount(components.ravel())[components] <= truth.size*.001)
    regions = dict(all=Ellipsis, gt=truth, background=~truth, small=small, peak=peak,
                   false_region=(~truth) & (f > threshold), detected=truth & (f > threshold))
    return {key: dict(distance=float(d[mask].sum(dtype=np.float64)), text=float(a[mask].sum(dtype=np.float64)),
                      pixels=int(d[mask].size)) for key, mask in regions.items()}


def shares(cases):
    pooled = {}
    for region in cases[0]["share"]:
        totals = {k: sum(c["share"][region][k] for c in cases) for k in ("distance", "text", "pixels")}
        den = totals["distance"] + totals["text"]
        pooled[region] = dict(**totals, distance_share=totals["distance"]/den if den else None,
                              text_share=totals["text"]/den if den else None)
    return pooled


def summary(points, names):
    rows = []
    for m in names:
        group = [p for p in points if p["method"] == m]
        for p in summaries.summarize(group):
            items = [r for r in group if r["dataset"] == p["dataset"]]
            rows.append(dict(p, method=m, small_components=sum(r["small_components"] for r in items),
                             small_hits_source_threshold=sum(r["small_hits_source_threshold"] for r in items)))
    return rows


def render(folder, row, truth, maps, source, max_side):
    """Portable JPEG heatmaps + compact interactive full-resolution ratio grid."""
    unchanged(row)
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(row["image_path"]) as img:
        dims = heat.thumbnail_size(img.size, max_side)
        original = img.convert("RGB").resize(dims, Image.Resampling.LANCZOS)
    original.save(folder / "original.jpg", quality=88)
    Image.fromarray(truth).resize(dims, Image.Resampling.NEAREST).save(folder / "gt.png")
    d, a = terms(maps)
    denominator = d + a
    ratio = np.divide(a, denominator, where=denominator > 0, out=np.zeros_like(a))
    packed = np.rint(10000*ratio).astype("<u2")
    packed[denominator <= 0] = 65535
    # Use a local script because fetching JSON and canvas readback of file://
    # images can be blocked by browser origin rules. Never use remote scripts.
    encoded = base64.b64encode(packed.tobytes()).decode("ascii")
    (folder / "share.js").write_text(f'branchShare("{row["id"]}","{encoded}");\n', encoding="ascii")
    thresholds = source["thresholds"]
    def color_image(key, rgb):
        Image.fromarray(rgb).resize(dims, Image.Resampling.BILINEAR).save(folder / (key+".jpg"), quality=85)
    for m, values in dict(maps, increment=a).items():
        if m in ("distance", "fusion", "increment"):
            high = max(1e-6, 1.5 * thresholds["fusion"]["pixel"])
            unit = values / high
        elif m == "positive":
            high = max(1e-6, thresholds["positive"]["pixel"] * 1.5, source["scales"]["signed"]["scale"])
            unit = values / high
        elif m == "signed":
            unit = .5 + values / (6 * source["scales"]["signed"]["scale"])
        else:
            # All mixed maps use the same standardized axes.
            unit = .5 + values / 12
        color_image(m, heat.jet(unit))
        if m in ("distance", "signed", "positive", "fusion"):
            pred = values > thresholds[m]["pixel"]
            color = np.asarray(original, dtype=np.float32).copy() * .7
            codes = (truth.astype("uint8")*2 + pred.astype("uint8"))
            overlay = np.asarray(Image.fromarray(codes).resize(dims, Image.Resampling.NEAREST))
            for index, rgb in enumerate(((244, 78, 67), (38, 142, 255), (38, 201, 136)), 1):
                color[overlay == index] = .38*color[overlay == index] + .72*np.array(rgb)
            Image.fromarray(np.clip(color, 0, 255).astype(np.uint8)).save(folder / (m+"_error.jpg"), quality=87)


def build_report(work, gallery, sampling, points, cases, source, names, ratios, gallery_maps, size, max_side):
    output = work / "reports"
    output.mkdir(parents=True, exist_ok=True)
    ids = {r["id"] for r in gallery}
    by_id = {c["id"]: c for c in cases}
    overview = summary(points, names)
    regions = []
    for c in cases:
        c["gallery"] = c["id"] in ids
    for ds in heat.TARGETS:
        group = [c for c in cases if c["dataset"] == ds]
        for cat in [""] + sorted({c["category"] for c in group}):
            items = [c for c in group if not cat or c["category"] == cat]
            for region, s in shares(items).items():
                regions.append(dict(dataset=ds, category=cat, region=region, **s))
    # Never overwrite an older published report, even for repeat exports.
    stem = f"sample{sampling['fraction']*100:g}_w{max_side}"
    destination = output / stem
    version = 1
    while destination.exists():
        version += 1
        destination = output / f"{stem}_v{version}"
    print(f"Gallery {len(gallery)} / {len(cases)}. Rendering offline package in {destination}")
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "publish"
        stage.mkdir()
        for i, row in enumerate(gallery, 1):
            rid = heat.component(row["id"])
            truth = evaluation_truth(row, size)[0]
            maps = gallery_maps(row)
            if contribution(maps, truth, source["thresholds"]["fusion"]["pixel"]) != by_id[rid]["share"]:
                raise ValueError(f"Gallery differs from evaluated prediction for {rid}")
            render(stage / "images" / rid, row, truth, maps, source, max_side)
            if i % 50 == 0:
                print(f"Rendered {i}/{len(gallery)}")
        csv_file(stage / "summary.csv", overview)
        csv_file(stage / "per_category.csv", points)
        csv_file(stage / "contributions.csv", regions)
        csv_file(stage / "per_image.csv", [
            dict(id=c["id"], dataset=c["dataset"], category=c["category"], filename=c["filename"],
                 label=c["label"], gallery=c["gallery"], method=m, **metric)
            for c in cases for m, metric in c["metrics"].items()])
        csv_file(stage / "per_image_contributions.csv", [
            dict(id=c["id"], dataset=c["dataset"], category=c["category"], filename=c["filename"],
                 label=c["label"], region=k, **s, replay_distance_max_error=c["replay"]["distance"],
                 replay_increment_max_error=c["replay"]["increment"])
            for c in cases for k, s in shares([c]).items()])
        heat.write_json(stage / "protocol.json", dict(source=source, sampling=sampling,
                                                     names=names, ratios=ratios, size=size))
        payload = dict(source=source, sampling={k: sampling[k] for k in ("fraction", "eligible", "selected")},
                       names=names, ratios=ratios, size=size, cases=cases, points=points,
                       summary=overview, shares=regions)
        content = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        (stage / "results.js").write_text("const report="+content+";\n", encoding="utf-8")
        (stage / "index.html").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
        archive = heat.pack_assets(stage, ARCHIVE, [p for p in stage.rglob("*") if p.is_file()])
        print(f"ZIP {archive.stat().st_size / 2**20:.1f} MiB   SHA256 {heat.sha256(archive)}")
        stage.rename(destination)
    print(f"HTML  {destination / 'index.html'}\nZIP   {destination / ARCHIVE}")
