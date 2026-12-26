"""Portable A/B experiment report, produced exclusively from sealed scores."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import label

import full_memory_residual_experiment as frozen
import render_four_dataset_heatmaps as heat
from build_coreset32_branch_report import summary
from build_patchcore_hr_report import csv_file
from tools.text_ablation import evaluation_truth


TEMPLATE = Path(__file__).resolve().parent / "asset" / "coreset32_top1.html"


def case_info(row, truth, channels, raw, state, value):
    """Use the actual peak of each fusion. Compute the region masks only once."""
    components, _ = label(truth, structure=np.ones((3, 3)))
    tiny = (components > 0) & (np.bincount(components.ravel())[components] <= truth.size*.001)
    regions = dict(all=Ellipsis, gt=truth, background=~truth, small=tiny)
    shares = {}
    for method in [*state["methods"], "AD", "BD"]:
        dist = channels[method[0]+"D"]
        scores = value(channels, method, state)
        gain = np.maximum(scores-dist, 0)
        peak = np.unravel_index(scores.argmax(), scores.shape)
        shares[method] = {k: [float(dist[mask].sum(dtype=np.float64)), float(gain[mask].sum(dtype=np.float64))]
                          for k, mask in dict(**regions, peak=peak).items()}
    counts = {key: np.bincount(bank[0].argmax(0).ravel(), minlength=24).tolist() for key, bank in raw.items()}
    return dict(id=row["id"], dataset=row["dataset"], category=row["category"],
                filename=Path(row["image_path"]).name, label=bool(row["mask_path"]),
                counts=counts, shares=shares, side=raw["A"].shape[-1],
                distance_drift=float(np.max(np.abs(channels["AD"]-channels["BD"]))),
                mean_drift=float(np.max(np.abs(channels["A0_text"]-channels["B0_text"]))))


def tables(cases, prompts):
    regions, directions = [], []
    for dataset in heat.TARGETS:
        group = [x for x in cases if x["dataset"] == dataset]
        for cat in [""] + sorted({x["category"] for x in group}):
            items = [x for x in group if not cat or x["category"] == cat]
            for bank in items[0]["counts"]:
                freq = np.sum([x["counts"][bank] for x in items], axis=0)
                for i, p in enumerate(prompts):
                    directions.append(dict(dataset=dataset, category=cat, bank=bank, direction=i+1, **p,
                                           count=int(freq[i]), frequency=float(freq[i]/freq.sum())))
            for name, parts in items[0]["shares"].items():
                for region in parts:
                    d, a = np.sum([x["shares"][name][region] for x in items], axis=0)
                    regions.append(dict(dataset=dataset, category=cat, method=name, region=region,
                                        distance=d, text=a, text_share=a/(d+a) if d+a else None,
                                        distance_share=d/(d+a) if d+a else None))
    return regions, directions


def render(folder, row, truth, channels, raw, state, prompts, max_side, value):
    frozen.unchanged(row)
    folder.mkdir(parents=True)
    with Image.open(row["image_path"]) as img:
        dims = heat.thumbnail_size(img.size, max_side)
        original = img.convert("RGB").resize(dims, Image.Resampling.LANCZOS)
    original.save(folder/"original.jpg", quality=88)
    nearest = Image.Resampling.NEAREST
    Image.fromarray(truth.astype(np.uint8)*255).resize(dims, nearest).save(folder/"gt.png")
    ranks = {}
    for key, bank in raw.items():
        order = np.argsort(-bank[0], axis=0, kind="stable")[:5].astype(np.uint8)
        ranks[key] = base64.b64encode(order.tobytes()).decode("ascii")
        win = Image.fromarray(order[0])
        win.putpalette(b"".join(bytes.fromhex(p["color"][1:]) for p in prompts))
        win.resize(dims, nearest).save(folder/(key+"_winner.png"))
    for method, limits in state["thresholds"].items():
        scores = value(channels, method, state)
        high = limits["pixel"] if method.endswith("_text") else state["thresholds"]["B0"]["pixel"]
        rgb = heat.jet(scores/max(1e-6, 1.5*high))
        Image.fromarray(rgb).resize(dims, Image.Resampling.BILINEAR).save(folder/(method+".jpg"), quality=84)
        if method.endswith("_text"):
            continue
        mask = truth.astype(np.uint8)*2 + (scores > limits["pixel"]).astype(np.uint8)
        overlay = np.asarray(Image.fromarray(mask).resize(dims, nearest))
        color = np.array(original, dtype=np.float32)*.7
        for index, rgb in enumerate(((244, 78, 67), (38, 142, 255), (38, 201, 136)), 1):
            color[overlay == index] = .38*color[overlay == index] + .72*np.array(rgb)
        Image.fromarray(np.clip(color, 0, 255).astype(np.uint8)).save(folder/(method+"_error.jpg"), quality=85)
        extra = np.maximum(scores-channels[method[0]+"D"], 0)
        ratio = np.divide(extra, scores, out=np.zeros_like(extra), where=scores > 0)
        indices = np.rint(254*ratio).astype(np.uint8)
        indices[scores <= 0] = 255
        image = Image.fromarray(indices)
        image.putpalette(heat.jet(np.linspace(0, 1, 255)).tobytes() + bytes([153]*3))
        image.resize(dims, nearest).save(folder/(method+"_share.png"))
    return ranks


def build(work, gallery, sampling, points, cases, state, prompts, predict, value, max_side, identity, evaluation):
    version = state["version"]
    output = work/"reports"
    output.mkdir(parents=True, exist_ok=True)
    stem = f"sample{sampling['fraction']*100:g}_w{max_side}"
    dest = output/stem
    revision = 1
    while dest.exists():
        revision += 1
        dest = output/f"{stem}_r{revision:02d}"
    archive = f"coreset32_top1_{version}.zip"
    overview = summary(points, state["names"])
    regions, frequencies = tables(cases, prompts)
    by_id = {x["id"]: x for x in cases}
    protocol = dict(version=version, source=state, experiment=identity, evaluation=evaluation, prompts=prompts)
    print(f"Rendering {len(gallery)}/{len(cases)} gallery images at {dest}")
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)/"publish"
        stage.mkdir()
        for i, row in enumerate(gallery, 1):
            rid = heat.component(row["id"])
            truth = evaluation_truth(row, state["eval_size"])[0]
            channels, raw = predict(row)
            info = case_info(row, truth, channels, raw, state, value)
            if any(by_id[rid][k] != v for k, v in info.items()):
                raise ValueError(f"Report differs from locked results for {rid}")
            ranks = render(stage/"images"/rid, row, truth, channels, raw, state, prompts, max_side, value)
            # Load these small scripts only for sampled cases. No fetch() or web server is needed.
            (stage/"images"/rid/"ranks.js").write_text(
                f'loadRanks("{rid}",{json.dumps(ranks)});\n', encoding="ascii")
            if i % 25 == 0:
                print(f"Rendered {i}/{len(gallery)}")
        ids = set(sampling["selected_ids"])
        for x in cases:
            x["gallery"] = x["id"] in ids

        def export(name, records):
            csv_file(stage/(name+".csv"), [dict(version=version, **item) for item in records])

        export("summary", overview)
        export("per_category", points)
        export("contributions", regions)
        export("directions", frequencies)
        export("visA_sweep", (dict(arm=k, chosen=v["strength"] == state["best"][k], **v)
                              for k, values in state["sweep"].items() for v in values))
        export("training", (dict(head=k, epoch=v["epoch"], selected=v["epoch"] == snap["epoch"], **v[k])
                            for k, snap in state["training"]["snapshots"].items()
                            for v in state["training"]["history"]))
        export("per_image", (dict(id=c["id"], dataset=c["dataset"], category=c["category"],
                                  filename=c["filename"], label=c["label"], gallery=c["gallery"],
                                  method=m, **metric)
                             for c in cases for m, metric in c["metrics"].items()))
        heat.write_json(stage/"protocol.json", dict(**protocol, sampling=sampling))
        payload = dict(**protocol, fraction=sampling["fraction"], summary=overview, points=points, cases=cases)
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        (stage/"results.js").write_text("const report="+data+";\n", encoding="utf-8")
        (stage/"index.html").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
        bundle = heat.pack_assets(stage, archive, [f for f in stage.rglob("*") if f.is_file()])
        print(f"ZIP {bundle.stat().st_size/2**20:.1f} MiB SHA256 {heat.sha256(bundle)}")
        stage.rename(dest)
    print(f"HTML  {dest/'index.html'}\nZIP   {dest/archive}")
