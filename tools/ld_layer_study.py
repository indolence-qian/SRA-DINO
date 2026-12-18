"""Pre-specified LD pilot cohort and layer-distance readouts. No fitting on LD."""
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import render_four_dataset_heatmaps as heat
from tools.prepare_ld_dataset import CLASS_NAMES, NUISANCE_CLASS, read_boxes
from tools.residual_text import fuse_views


BLOCKS = [1, 6, 12, 18, 24]  # one-based; the first is a separate probe
WEIGHTS = {
    "equal": [0, 25, 25, 25, 25],
    "early": [0, 40, 30, 20, 10],
    "front": [0, 70, 10, 10, 10],
    "late": [0, 10, 20, 30, 40],
}
DUAL = tuple(WEIGHTS)
for i, block in enumerate(BLOCKS):
    WEIGHTS[f"b{block}"] = [100 * int(j == i) for j in range(len(BLOCKS))]
METHODS = list(WEIGHTS) + ["dual_" + name for name in DUAL]
OFFICIAL = {"equal": "full_hr", "dual_equal": "dual_hr"}
QUOTAS = {"structure": 4, "appearance": 4, "normal": 2}


def classify(ids, structure, appearance):
    if not ids:
        return "normal"
    if NUISANCE_CLASS in ids:
        return "nuisance"
    if ids <= structure:
        return "structure"
    if ids <= appearance:
        return "appearance"
    return "mixed_or_other"


def sample(rows, seed):
    """Random hash order independent of scores and input order. Prefer distinct captures."""
    def rank(r):
        return heat.fingerprint([seed, r["id"]])

    chosen, seen = [], set()
    for kind, count in QUOTAS.items():
        group = sorted((r for r in rows if r["kind"] == kind), key=rank)
        if not group:
            raise ValueError(f"No eligible LD test images for {kind}. Check the class mapping and manifest.")
        first, repeats = [], []
        for r in group:
            (repeats if r["capture"] in seen else first).append(r)
            seen.add(r["capture"])
        chosen.extend((first + repeats)[:count])
    # Preserve the two controls. Never silently label a different defect as the missing type.
    selected = {r["id"] for r in chosen}
    spare = [r for r in rows if r["id"] not in selected and r["kind"] in ("structure", "appearance")]
    used = {r["capture"] for r in chosen}
    for _ in range(sum(QUOTAS.values()) - len(chosen)):
        if not spare:
            break
        r = min(spare, key=lambda x: (x["capture"] in used, rank(x)))
        spare.remove(r)
        chosen.append(r)
        used.add(r["capture"])
    return chosen


def dataset_file(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Invalid dataset path: {name}")
    return path


def match_test_images(root, targets, items):
    """Join by original bytes, not decoder output. Never substitute an image by name."""
    ld = [r for r in targets if r["dataset"] == "ld" and r["partition"] == "eval"]
    by_sha = {r["image_sha"]: r for r in ld}
    if not ld or len(by_sha) != len(ld) or len({r["id"] for r in ld}) != len(ld):
        raise ValueError("Expected nonempty frozen LD TEST with unique image_sha and id")
    by_name = {(r["category"], Path(r["image_path"]).name): r for r in ld}
    seen, matched, rgb_differences = set(), [], []
    print(f"LD preflight: frozen={len(ld)}, LD_DATA_ROOT={root}", flush=True)
    for item in items:
        if item["split"] != "test":
            continue
        image = dataset_file(root, item["image_path"])
        digest = heat.sha256(image)
        if digest != item["image_sha256"]:
            raise ValueError(f"LD image_sha256 mismatch for {image}: disk={digest}, "
                             f"LD manifest={item['image_sha256']}. Check LD_DATA_ROOT and the original JPG.")
        row = by_sha.get(digest)
        if row is None:
            # A name match is only a diagnostic hint, never an identity check.
            hint = by_name.get((item["category"], image.name))
            expected = hint["image_sha"] if hint else "no corresponding category/filename"
            raise ValueError(f"LD image_sha mismatch for {image}: disk and LD manifest={digest}, "
                             f"paper={expected}. Check LD_DATA_ROOT against the frozen run.")
        rid = row["id"]
        if rid in seen:
            raise ValueError(f"Duplicate LD test image: {image}, paper id={rid}")
        seen.add(rid)
        with Image.open(image) as raw:
            size = list(raw.size)
        # JSON integer/boolean and string "0"/"1" must agree ("0" is truthy in Python).
        label = {"0": 0, "1": 1}.get(item["is_anomaly"], item["is_anomaly"])
        checks = (
            ("category", row["category"], item["category"]),
            ("native_size", list(row["native_size"]), list(item["native_size"])),
            ("disk native_size", list(row["native_size"]), size),
            ("is_anomaly", int(bool(row["mask_path"])), label),
            ("mask_path presence", bool(row["mask_path"]), bool(item["mask_path"])),
        )
        for field, expected, actual in checks:
            if actual != expected:
                raise ValueError(f"LD {field} mismatch for {image} (id={rid}): paper={expected!r}, "
                                 f"LD={actual!r}. Check LD_DATA_ROOT against the frozen run.")
        # JPEG decoders can differ even when both manifests and the on-disk
        # stream have the very same SHA-256. Keep the original frozen identity.
        if row["rgb_sha"] != item["rgb_sha256"]:
            rgb_differences.append(dict(id=rid, filename=image.name, image_sha=digest,
                                        paper_rgb=row["rgb_sha"], export_rgb=item["rgb_sha256"]))
        matched.append((row, item, image))
    missing = [r for r in ld if r["id"] not in seen]
    if missing:
        raise ValueError(f"Incomplete LD TEST: matched {len(matched)}/{len(ld)}. First missing paper image "
                         f"{missing[0]['image_path']} (id={missing[0]['id']}). Check LD_DATA_ROOT.")
    print(f"LD preflight: verified {len(matched)}/{len(ld)} file SHA-256, category, size and image labels. "
          f"RGB metadata differences={len(rgb_differences)}.", flush=True)
    if rgb_differences:
        print(f"LD warning: RGB hashes differ for byte-identical images. First: {rgb_differences[0]}", flush=True)
    return matched, rgb_differences


def select_panel(root, targets, seed, structure, appearance):
    if (not structure or not appearance or structure & appearance or
            not (structure | appearance) <= set(range(len(CLASS_NAMES))) - {NUISANCE_CLASS}):
        raise ValueError("Provide disjoint, nonempty defect ID lists excluding nuisance class 5")
    candidates, counts, classes = [], Counter(), Counter()
    manifest = root / "manifest.json"
    matched, rgb_differences = match_test_images(root, targets, heat.read_json(manifest))
    for r, item, image in matched:
        label = dataset_file(root, item["label_path"])
        if heat.sha256(label) != item["label_sha256"]:
            raise ValueError(f"Changed YOLO labels: {label}")
        boxes = read_boxes(label, item["native_size"])
        ids = {box["class_id"] for box in boxes}
        if boxes != item["boxes"] or bool(ids - {NUISANCE_CLASS}) != bool(r["mask_path"]):
            raise ValueError(f"Inconsistent YOLO annotation: {label}")
        kind = classify(ids, structure, appearance)
        counts[kind] += 1
        classes.update(CLASS_NAMES[i] for i in ids)
        if kind not in QUOTAS:
            continue
        candidates.append(dict(r, image_path=str(image),
                               mask_path=str(dataset_file(root, item["mask_path"])) if r["mask_path"] else None,
                               mask_sha=item["mask_sha256"], capture=item["group"], kind=kind,
                               class_ids=sorted(ids), names=[CLASS_NAMES[i] for i in sorted(ids)],
                               label=bool(r["mask_path"]), filename=Path(item["image_path"]).name,
                               bounds=[b["pixel_xyxy_exclusive"] for b in boxes]))
    print(f"LD eligibility before scoring: {dict(counts)}, class counts: {dict(classes)}", flush=True)
    panel = sample(candidates, seed)
    audit = dict(seed=seed, requested=QUOTAS, selected=dict(Counter(r["kind"] for r in panel)),
                 verified_files=len(matched), rgb_differences=rgb_differences,
                 eligible=dict(counts), classes=dict(classes), manifest_sha=heat.sha256(manifest),
                 structure=sorted(structure), appearance=sorted(appearance),
                 rule="SHA256(seed, id), prefer distinct captures within each group, fill with other eligible defects")
    return panel, audit


@torch.inference_mode()
def weighted_maps(distances, boxes, cfg, device):
    side = cfg["image_size"] // cfg["patch_size"]
    x = torch.as_tensor(distances, dtype=torch.float32, device=device)
    if x.shape != (5, len(BLOCKS), side, side) or not torch.isfinite(x).all() or x.min() < 0:
        raise ValueError("Expected finite per-view distances for B1, B6, B12, B18 and B24")
    weights = x.new_tensor(list(WEIGHTS.values())) / 100
    maps = torch.einsum("ml,vlhw->vmhw", weights, x)
    maps[:, 0] = x[:, 1:].mean(1)
    result = fuse_views(maps[None], torch.as_tensor(boxes)[None], cfg["eval_size"], True, cfg["high_weight"])
    return dict(zip(WEIGHTS, result[0].cpu().numpy()))


def comparisons(visual, bonus, sealed=None):
    """The original text increment is held fixed after linear spatial blending."""
    result = dict(visual)
    if sealed is not None:
        result["equal"] = sealed["full_hr"]
        bonus = sealed["dual_hr"] - sealed["full_hr"]
    for name in DUAL:
        result["dual_" + name] = result[name] + bonus
    if sealed is not None:
        result["dual_equal"] = sealed["dual_hr"]
    if any(not np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite layer scores")
    return result


def thresholds(samples, cfg, original):
    """As in full_memory_residual_experiment.thresholds, use only normal VisA CAL."""
    maxima, pixels = {k: [] for k in METHODS}, {k: [] for k in METHODS}
    for row, maps in samples:
        if row["dataset"] != "visa" or row["mask_path"] or row["partition"] != "train":
            raise ValueError("Only held-out VisA normal CAL images are allowed")
        for name, values in maps.items():
            maxima[name].append(float(values.max()))
            pixels[name].append(values.ravel()[::max(1, values.size // 8192)].copy())
    result = {}
    for name in METHODS:
        if name in OFFICIAL:
            result[name] = original[OFFICIAL[name]]
            continue
        pool = np.concatenate(pixels[name])
        image = float(np.quantile(maxima[name], 1-cfg["image_fpr"], method="higher"))
        pixel = float(np.quantile(pool, 1-cfg["pixel_fpr"], method="higher"))
        spread = float(np.quantile(pool, .75) - np.quantile(pool, .25))
        result[name] = dict(image=image, pixel=pixel, display_scale=max(1e-6, spread, .15*pixel),
                            normal_images=len(maxima[name]),
                            observed_cal_image_fpr=float(np.mean(np.asarray(maxima[name]) > image)))
    return result
