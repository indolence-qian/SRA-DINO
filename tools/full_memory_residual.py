"""Exact cosine retrieval against disk-backed, unsampled normal patch banks."""

from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize


def pool_path(folder, layer, scale):
    return Path(folder) / f"{scale}_{layer}.npy"


@torch.inference_mode()
def match_pool(query, pool, prefix, query_chunk, bank_chunk):
    """Return signed full-bank residuals and the nested four-reference distances.

    Transfer one bank chunk at a time. In the shared prefix, the same matrix
    product supplies both methods. Strict updates preserve first-index ties.
    """
    if (query.ndim != 2 or pool.ndim != 2 or query.shape[1] != pool.shape[1]
            or not 0 < prefix <= len(pool) or min(query_chunk, bank_chunk) < 1):
        raise ValueError("Invalid full-bank retrieval geometry")
    query = normalize(query.float(), dim=-1)
    best = query.new_full((len(query),), -torch.inf)
    best_four = best.clone()
    nearest = torch.empty_like(query)
    nearest_four = torch.empty_like(query)
    slices = ((0, prefix, True), (prefix, len(pool), False))
    for begin, end, shared in slices:
        for start in range(begin, end, bank_chunk):
            copied = np.array(pool[start:min(start + bank_chunk, end)], copy=True)
            normal = normalize(torch.from_numpy(copied).to(query.device, torch.float32), dim=-1)
            for offset in range(0, len(query), query_chunk):
                part = slice(offset, offset + query_chunk)
                score, index = (query[part] @ normal.T).max(dim=-1)
                candidate = normal[index]
                improve = score > best[part]
                nearest[part] = torch.where(improve[:, None], candidate, nearest[part])
                best[part] = torch.maximum(best[part], score)
                if shared:
                    improve = score > best_four[part]
                    nearest_four[part] = torch.where(improve[:, None], candidate, nearest_four[part])
                    best_four[part] = torch.maximum(best_four[part], score)
    if not torch.isfinite(best).all() or not torch.isfinite(best_four).all():
        raise ValueError("Nonfinite normal match")
    return query - nearest, (query - nearest_four).norm(dim=-1)


@torch.inference_mode()
def residual_views(views, pools, projection, cfg):
    """Match in original DINO space, then project only the T3 input."""
    side = cfg["image_size"] // cfg["patch_size"]
    patches, layers = side ** 2, len(cfg["layers"])
    expected = (5, layers, patches, cfg["input_dim"])
    if tuple(views.shape) != expected or not torch.isfinite(views).all():
        raise ValueError(f"Expected finite five-view DINO tokens: {expected}")
    residual = views.new_empty((5, layers, cfg["feature_dim"], side, side), dtype=torch.float32)
    distance = views.new_empty((5, layers, side, side), dtype=torch.float32)
    four_distance = torch.empty_like(distance)
    for layer in range(layers):
        for scale, indices in (("global", [0]), ("local", [1, 2, 3, 4])):
            query = views[indices, layer].reshape(-1, cfg["input_dim"])
            delta, four = match_pool(query, pools[layer, scale], 4 * len(indices) * patches,
                                     cfg["query_chunk"], cfg["bank_chunk"])
            shape = (len(indices), side, side)
            residual[indices, layer] = (delta @ projection).reshape(*shape, -1).permute(0, 3, 1, 2)
            distance[indices, layer] = delta.norm(dim=-1).reshape(shape)
            four_distance[indices, layer] = four.reshape(shape)
    return residual.to(torch.float16), distance, four_distance
