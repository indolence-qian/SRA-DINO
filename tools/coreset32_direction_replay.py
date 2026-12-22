"""Recover raw CLIP-pair scores from the frozen Coreset32 T3 snapshot."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

import coreset32_branch_4090 as fast


def attention(scores, temperature):
    """Parameter-free softmax over the final (direction) axis."""
    weights = np.exp((scores - scores.max(axis=-1, keepdims=True)) / temperature)
    return weights / weights.sum(axis=-1, keepdims=True)


@torch.inference_mode()
def raw_directions(model, batch, rms):
    """Return [B,5,24,H,W] before calibration, in the text bank's pair order."""
    residual = fast.frozen.scores.scaled_residual(batch, rms, "HR")
    if (residual.ndim != 6 or residual.shape[1] != 5 or
            residual.shape[2] != len(model.projectors) or model.directions.shape[0] != 24):
        raise ValueError("Expected five views, matching T3 layers and 24 paired text directions")

    layers, reference = [], []
    for layer, projector in enumerate(model.projectors):
        z = projector(residual[:, :, layer].permute(0, 1, 3, 4, 2))
        layers.append((z @ model.directions.T).permute(0, 1, 4, 2, 3))
        # Use the actual frozen T3 readout on the same activations, preserving
        # the original order of reductions (directions first, then layers).
        reference.append(model.readout(z).permute(0, 1, 4, 2, 3))
        del z
    raw = torch.stack(layers).mean(0)
    if not torch.allclose(raw.mean(2, keepdim=True), torch.stack(reference).mean(0),
                          atol=2e-6, rtol=1e-5):
        raise ValueError("Mean of raw direction scores does not match the frozen T3 readout")
    return raw


@torch.inference_mode()
def patch_scores(data, model, decision, device):
    """VisA records already contain the quantized residuals and core distance."""
    residual = torch.as_tensor(data["residual"], device=device)[None].float()
    rms = torch.as_tensor(decision["rms"], device=device, dtype=torch.float32)
    raw = raw_directions(model, {"residual": residual}, rms)
    distance = torch.as_tensor(data["distance"], device=device).float()
    if distance.shape != residual.shape[1:3] + residual.shape[-2:]:
        raise ValueError("VisA distance and residual grids disagree")
    scores = torch.cat((distance.mean(1, keepdim=True), raw[0]), 1).cpu().numpy()
    boxes = np.asarray(data["boxes"], dtype=np.float32)
    if boxes.shape != (5, 4) or not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid VisA direction scores or view boxes")
    return dict(scores=scores, boxes=boxes)


@contextmanager
def direction_mode():
    """Reuse the 4090 batcher, core bank search and FP16 residual round-trip."""
    def readout(model, kind, batch, scale, variant, calibration):
        if (kind, variant) != ("text", "HR"):
            raise ValueError("The direction cache requires the five-view text branch")
        return raw_directions(model, batch, scale)

    # Only the driver thread scores images. Worker threads decode input bytes.
    old_map = fast.frozen.scores.calibrated_map
    old_patch = fast.original.patch_scores
    try:
        fast.frozen.scores.calibrated_map = readout
        fast.original.patch_scores = patch_scores
        yield
    finally:
        fast.original.patch_scores = old_patch
        fast.frozen.scores.calibrated_map = old_map


def cache(args, cfg, decision, rows, refs, identity):
    """Publish [D, raw_1, ..., raw_24] using the original lock/resume protocol."""
    identity = dict(identity, direction_schema="core_distance_plus_24_raw_pairs_v1")
    with direction_mode():
        return fast.cache(args, cfg, decision, rows, refs, identity)
