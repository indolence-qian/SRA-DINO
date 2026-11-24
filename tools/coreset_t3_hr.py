"""Cosine-weighted normal references and five-view frozen T3 inference."""
import math

import torch
from torch.nn.functional import normalize

from residual_text_experiment import calibrated_map
from tools.residual_text import fuse_views


def normal_residual(query, bank, temperature, chunk):
    """Use the entire same-layer/scale bank in a softmax for each query patch."""
    if not math.isfinite(temperature) or temperature <= 0 or chunk < 1:
        raise ValueError("Need positive temperature and query chunk size")
    if query.ndim != 2 or bank.ndim != 2 or query.shape[1] != bank.shape[1] or not len(bank):
        raise ValueError("Expected nonempty compatible patch features")
    query = normalize(query.float(), dim=-1)
    bank = normalize(bank.float(), dim=-1)
    residuals = []
    for patches in query.split(chunk):
        logits = patches @ bank.T
        weights = torch.softmax((logits - logits.amax(dim=-1, keepdim=True)) / temperature, dim=-1)
        residuals.append(patches - weights @ bank)
    return torch.cat(residuals)


@torch.inference_mode()
def predict(views, boxes, bank, projection, text, rms, calibration, cfg):
    side = cfg["image_size"] // cfg["patch_size"]
    layers = len(cfg["layers"])
    if tuple(views.shape) != (5, layers, side**2, cfg["input_dim"]):
        raise ValueError("Expected one global and four native local views")
    features = torch.empty((5, layers, cfg["feature_dim"], side, side), device=views.device)
    for layer in range(layers):
        for scale, view_ids in (("global", (0,)), ("local", (1, 2, 3, 4))):
            memory = torch.as_tensor(bank[f"{scale}_{layer}"], device=views.device)
            indices = list(view_ids)
            queries = views[indices, layer].reshape(-1, cfg["input_dim"])
            residual = normal_residual(queries, memory, cfg["temperature"], cfg["query_chunk"])
            projected = (residual @ projection).reshape(len(indices), side, side, cfg["feature_dim"])
            features[indices, layer] = projected.permute(0, 3, 1, 2)
    batch = {"residual": features[None], "boxes": torch.as_tensor(boxes, device=views.device)[None]}
    # Reuse the pinned T3 branch's input RMS, score calibration and positive view response.
    maps = calibrated_map(text, "text", batch, rms, "HR", calibration).clamp_min(0.)
    return fuse_views(maps, batch["boxes"], cfg["eval_size"], True, cfg["high_weight"])[0, 0].cpu().numpy()
