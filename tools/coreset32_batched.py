"""Batch frozen five-view inference without changing the sealed extractor."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

import full_memory_residual_experiment as frozen
from tools.coreset32_residual import bank_name, nearest_delta
from tools.residual_text import image_geometry
from tools.residual_text_runtime import normalized_boxes


@contextmanager
def reference_kernels(model):
    """Keep the two batch-sensitive bf16 kernels at the original view shape.

    A large leading dimension can change the cuDNN convolution algorithm and
    the split-K reduction of the MLP down projection. Preserve the single-view
    shapes there while batching the rest of DINO. No state_dict changes.
    """
    def single_view(call):
        def apply(x):
            return torch.cat([call(v) for v in x.split(1)], dim=0)
        return apply

    modules = [model.patch_embed, *(block.mlp.fc2 for block in model.blocks)]
    saved = [module.__dict__.get("forward") for module in modules]
    try:
        for module in modules:
            module.forward = single_view(module.forward)
        yield
    finally:
        for module, old in zip(modules, saved):
            if old is None:
                module.__dict__.pop("forward", None)
            else:
                module.forward = old


def decode(row, cfg):
    # Verify and decode the same bytes, avoiding two reads on network storage.
    raw = Path(row["image_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["image_sha"]:
        raise ValueError(f"Image changed after prepare: {row['id']}")
    with Image.open(io.BytesIO(raw)) as source:
        image = source.convert("RGB")
    if list(image.size) != list(row["native_size"]):
        raise ValueError(f"Image size changed: {row['id']}")
    boxes = image_geometry(*image.size, cfg["tile_fraction"])
    size = cfg["image_size"]
    views = np.empty((5, size, size, 3), dtype=np.uint8)
    for i, rect in enumerate(boxes):
        crop = image if not i else image.crop(rect)
        views[i] = np.asarray(crop.resize((size, size), Image.Resampling.BILINEAR))
    return views, normalized_boxes(boxes, image.size)


def prefetch(rows, cfg, workers, depth):
    """Bound the queue and keep output ordered by the manifest, including retries."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for row in rows:
            pending.append(pool.submit(decode, row, cfg))
            if len(pending) >= depth:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


@torch.inference_mode()
def encode(extractor, host):
    """Return [image, view, layer, patch, channel], preserving HWC memory layout."""
    cfg, device = extractor.cfg, extractor.device
    count = len(host)
    pixels = host.flatten(0, 1).permute(0, 3, 1, 2).to(device, non_blocking=True).float() / 255
    mean = pixels.new_tensor([.485, .456, .406])[None, :, None, None]
    std = pixels.new_tensor([.229, .224, .225])[None, :, None, None]
    amp = (torch.autocast("cuda", dtype=torch.bfloat16)
           if device.type == "cuda" and cfg["precision"] == "bf16" else nullcontext())
    extractor.tokens.clear()
    try:
        with amp:
            extractor.model((pixels - mean) / std)
        patches = (cfg["image_size"] // cfg["patch_size"])**2
        expected = (5*count, patches, cfg["input_dim"])
        if set(extractor.layers) != set(extractor.tokens) or any(
                tuple(v.shape) != expected for v in extractor.tokens.values()):
            raise ValueError(f"Expected batched DINO hooks of shape {expected}")
        # Write directly to final storage, releasing consumed hook outputs.
        features = pixels.new_empty(count*5, len(extractor.layers), patches, cfg["input_dim"])
        for i, layer in enumerate(extractor.layers):
            normalize(extractor.tokens.pop(layer), dim=-1, out=features[:, i])
        return features.unflatten(0, (count, 5))
    finally:
        extractor.tokens.clear()


@torch.inference_mode()
def readout(features, pools, projection, cfg, model, rms, calibration, query_chunk):
    """Score the core bank only. The unused four-reference control is not queried."""
    n, views, layers, patches, dim = features.shape
    side = cfg["image_size"] // cfg["patch_size"]
    distance = features.new_empty(n, views, layers, side, side)
    residual = features.new_empty(n, views, layers, cfg["feature_dim"], side, side, dtype=torch.float16)
    for layer in range(layers):
        for name, idx in (("global", slice(0, 1)), ("local", slice(1, 5))):
            q = normalize(features[:, idx, layer].reshape(-1, dim), dim=-1)
            delta = nearest_delta(q, pools[bank_name("core", layer, name)], query_chunk, cfg["bank_chunk"])
            distance[:, idx, layer] = delta.norm(dim=-1).reshape(n, -1, side, side)
            projected = (delta @ projection).reshape(n, -1, side, side, cfg["feature_dim"])
            residual[:, idx, layer] = projected.permute(0, 1, 4, 2, 3)
            del q, delta, projected
    # The sealed replay quantizes the projection to FP16 before the FP32 text head.
    text = frozen.scores.calibrated_map(model, "text", {"residual": residual.float()}, rms, "HR", calibration)
    return torch.cat([distance.mean(2, keepdim=True), text], 2)


@torch.inference_mode()
def infer(items, extractor, pools, model, rms, decision, query_chunk):
    # Stage a single contiguous transfer. The text head uses smaller sub-batches
    # so its large per-patch hidden activations do not set the DINO batch limit.
    host = torch.empty((len(items), *items[0][0].shape), dtype=torch.uint8,
                       pin_memory=extractor.device.type == "cuda")
    array = host.numpy()
    for i, (views, _) in enumerate(items):
        array[i] = views
    features = encode(extractor, host)
    results = [readout(part, pools, extractor.projection, extractor.cfg, model, rms,
                       decision["text_calibration"], query_chunk) for part in features.split(8)]
    values = torch.cat(results).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite batched branch scores")
    return values
