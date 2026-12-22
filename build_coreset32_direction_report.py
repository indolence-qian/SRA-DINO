"""Offline visualization and audit tables for patch-wise text selection."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

import render_four_dataset_heatmaps as heat
from build_coreset32_branch_report import contribution, summary
from build_patchcore_hr_report import csv_file
from tools.coreset32_direction_replay import attention
from tools.residual_text_runtime import unchanged
from tools.text_ablation import evaluation_truth


ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "asset" / "coreset32_direction_study.html"
LABELS = ("通用表面 整体状态 质量 完整性 外观 表面损伤 裂纹 划痕 孔洞 断裂 凹陷 形变 "
          "边缘 污染 污渍 变色 纹理 图案 缺件 多余材料 错位 脱落 磨损 均匀性").split()
COLORS = ("20639b d65736 148979 9154ab 81752c 3e7bb3 bd2644 c08b20 224a68 668d30 e77d3e 704598 "
          "177498 b75082 498248 7e5140 306ab7 259688 a56227 655db5 983e52 7d8520 466973 825571").split()


def prompt_metadata(cfg):
    if cfg["prompts"] != heat.read_json(ROOT / "configs" / "text_ablation_prompts_v1.json"):
        raise ValueError("The order or content of the sealed prompt bank differs")
    return [dict(p, cn=label, color="#"+color) for p, label, color in zip(cfg["prompts"], LABELS, COLORS)]


def encoded_ranks(raw, temperature):
    """Per full-view cell: 5 direction IDs + 5 uint16 softmax weights, display only."""
    scores = np.ascontiguousarray(raw.reshape(24, -1).T)
    indices = np.argsort(-scores, axis=-1, kind="stable")[:, :5]
    weights = np.take_along_axis(attention(scores, temperature), indices, axis=-1)
    packed = np.rint(weights * 65535.).astype("<u2").view(np.uint8)
    pairs = np.concatenate([indices.astype(np.uint8), packed], axis=-1)
    return base64.b64encode(pairs.tobytes()).decode("ascii")


def case_info(row, maps, winner, truth, source, arms):
    # Never subtract a replayed distance from a historical fusion.
    d, f = maps["distance"], maps["fusion"]
    if d.min() < 0 or (f-d).min() < -2e-6:
        raise ValueError("Invalid decomposition of sealed fusion")
    replay = dict(distance=float(np.max(np.abs(maps["replay_d"]-d))),
                  increment=float(np.max(np.abs(source["strength"]*maps["mean_text"]-(f-d)))))
    share = {}
    for arm in ("fusion", *arms):
        distance = d if arm == "fusion" else maps["replay_d"]
        pair = dict(distance=distance, fusion=maps[arm])
        share[arm] = contribution(pair, truth, source["thresholds"][arm]["pixel"])
    return dict(id=row["id"], dataset=row["dataset"], category=row["category"],
                filename=Path(row["image_path"]).name, label=bool(row["mask_path"]),
                replay=replay, share=share, counts=np.bincount(winner.ravel(), minlength=24).tolist(),
                side=winner.shape[0])


def render(folder, row, truth, maps, winner, source, arms, max_side, prompts):
    unchanged(row)
    folder.mkdir(parents=True)
    with Image.open(row["image_path"]) as img:
        dims = heat.thumbnail_size(img.size, max_side)
        original = img.convert("RGB").resize(dims, Image.Resampling.LANCZOS)
    original.save(folder / "original.jpg", quality=88)
    nearest = Image.Resampling.NEAREST
    Image.fromarray(truth.astype(np.uint8)*255).resize(dims, nearest).save(folder / "gt.png")
    indexed = Image.fromarray(winner)
    indexed.putpalette(b"".join(bytes.fromhex(p["color"][1:]) for p in prompts))
    indexed.resize(dims, nearest).save(folder / "winner.png")
    limits = source["thresholds"]
    for method, values in maps.items():
        scale = limits[method if method.endswith("_text") else "fusion"]["pixel"]
        rgb = heat.jet(values / max(1e-6, 1.5*scale))
        Image.fromarray(rgb).resize(dims, Image.Resampling.BILINEAR).save(folder / (method+".jpg"), quality=85)
        if method not in arms:
            continue
        pred = values > limits[method]["pixel"]
        codes = truth.astype(np.uint8)*2 + pred.astype(np.uint8)
        overlay = np.asarray(Image.fromarray(codes).resize(dims, nearest))
        color = np.asarray(original, dtype=np.float32)*.7
        for index, rgb in enumerate(((244, 78, 67), (38, 142, 255), (38, 201, 136)), 1):
            color[overlay == index] = .38*color[overlay == index] + .72*np.array(rgb)
        Image.fromarray(np.clip(color, 0, 255).astype(np.uint8)).save(folder / (method+"_error.jpg"), quality=87)
        extra = np.maximum(values-maps["replay_d"], 0)
        ratio = np.divide(extra, values, where=values > 0, out=np.zeros_like(values))
        # 255 reserved for zero denominator. Palette PNG keeps the archive portable.
        indices = np.rint(254*ratio).astype(np.uint8)
        indices[values <= 0] = 255
        share = Image.fromarray(indices)
        share.putpalette(heat.jet(np.linspace(0, 1, 255)).tobytes() + bytes([153]*3))
        share.resize(dims, nearest).save(folder / (method+"_share.png"))


def group_tables(cases, prompts):
    regions, directions = [], []
    for ds in heat.TARGETS:
        group = [c for c in cases if c["dataset"] == ds]
        for cat in [""] + sorted({c["category"] for c in group}):
            items = [c for c in group if not cat or c["category"] == cat]
            counts = np.sum([c["counts"] for c in items], axis=0)
            for idx, p in enumerate(prompts):
                directions.append(dict(dataset=ds, category=cat, direction=idx+1, **p,
                                       count=int(counts[idx]), frequency=float(counts[idx]/counts.sum())))
            for arm, data in items[0]["share"].items():
                for region in data:
                    totals = {k: sum(c["share"][arm][region][k] for c in items)
                              for k in ("distance", "text", "pixels")}
                    den = totals["distance"] + totals["text"]
                    regions.append(dict(dataset=ds, category=cat, method=arm, region=region, **totals,
                                        distance_share=totals["distance"]/den if den else None,
                                        text_share=totals["text"]/den if den else None))
    return regions, directions


def build(work, gallery, sampling, points, cases, source, names, arms, predict, size, max_side, prompts):
    version = source["version"]
    output = work / "reports"
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"sample{sampling['fraction']*100:g}_w{max_side}"
    stem = destination.name
    revision = 1
    while destination.exists():
        revision += 1
        destination = output / f"{stem}_r{revision:02d}"
    archive = f"coreset32_directions_{version}.zip"
    by_id = {c["id"]: c for c in cases}
    overview = summary(points, names)
    regions, directions = group_tables(cases, prompts)
    print(f"Gallery {len(gallery)} / {len(cases)}. Rendering offline package in {destination}")
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "publish"
        stage.mkdir()
        for i, row in enumerate(gallery, 1):
            rid = heat.component(row["id"])
            truth = evaluation_truth(row, size)[0]
            maps, winner, raw = predict(row)
            info = case_info(row, maps, winner, truth, source, arms)
            if any(by_id[rid][k] != v for k, v in info.items()):
                raise ValueError(f"Gallery differs from evaluation for {rid}")
            render(stage / "images" / rid, row, truth, maps, winner, source, arms, max_side, prompts)
            by_id[rid]["winner"] = winner.ravel().tolist()
            by_id[rid]["ranks"] = encoded_ranks(raw, source["temperature"])
            if i % 50 == 0:
                print(f"Rendered {i}/{len(gallery)}")
        for c in cases:
            c["gallery"] = "winner" in c

        def export(name, rows):
            csv_file(stage / (name+".csv"), [dict(version=version, **item) for item in rows])

        export("summary", overview)
        export("per_category", points)
        export("contributions", regions)
        export("directions", directions)
        export("per_image", (dict(id=c["id"], dataset=c["dataset"], category=c["category"],
                                  filename=c["filename"], label=c["label"], gallery=c["gallery"],
                                  method=m, **metric)
                             for c in cases for m, metric in c["metrics"].items()))
        protocol = dict(version=version, source=source, names=names, arms=arms, size=size, prompts=prompts)
        heat.write_json(stage / "protocol.json", dict(**protocol, sampling=sampling,
                        evaluation_lock=heat.read_json(work / "evaluation_lock.json"),
                        cache_identity=heat.read_json(work / "branch_lock.json")["identity"]))
        payload = dict(**protocol, sampling={k: sampling[k] for k in ("fraction", "eligible", "selected")},
                       cases=cases, points=points, summary=overview)
        content = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        (stage / "results.js").write_text("const report="+content+";\n", encoding="utf-8")
        (stage / "index.html").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
        package = heat.pack_assets(stage, archive, [p for p in stage.rglob("*") if p.is_file()])
        print(f"ZIP {package.stat().st_size / 2**20:.1f} MiB   SHA256 {heat.sha256(package)}")
        stage.rename(destination)
    print(f"HTML  {destination / 'index.html'}\nZIP   {destination / archive}")
