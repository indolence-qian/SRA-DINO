"""Resident exact cosine search over independently sampled four/32-image banks."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import normalize

from tools.patchcore_hr import budget_sizes, select_indices, stable_seed


@dataclass
class Candidates:
    tokens_per_image: int
    pool_size: int
    budget: int
    positions: np.ndarray
    values: np.ndarray


def candidate_plan(cfg, count, key):
    """Choose bounded candidate indices before DINO encoding; keep no dense bank."""
    patches = (cfg["image_size"] // cfg["patch_size"]) ** 2
    plans = {}
    for arm, images in (("core", count), ("four", 4)):
        budgets = budget_sizes(cfg["bank_budget"], images * patches, images * 4 * patches)
        for layer in range(len(cfg["layers"])):
            for scale, per_view, budget in zip(("global", "local"), (1, 4), budgets):
                tokens = per_view * patches
                pool_size = images * tokens
                # If only the original four are available, the two arms must
                # select the very same bank rather than a random-arm effect.
                seed = stable_seed(cfg["seed"], key, images, layer, scale, "candidate")
                positions = np.sort(np.random.default_rng(seed).choice(
                    pool_size, size=min(pool_size, cfg["candidate_limit"]), replace=False))
                plans[arm, layer, scale] = Candidates(tokens, pool_size, budget, positions,
                    np.empty((len(positions), cfg["input_dim"]), np.float16))
    return plans


def add_candidates(plans, index, views):
    patches = views.shape[2]
    for (_, layer, scale), plan in plans.items():
        begin = index * plan.tokens_per_image
        lo, hi = np.searchsorted(plan.positions, (begin, begin + plan.tokens_per_image))
        if hi > lo:
            view, patch = np.divmod(plan.positions[lo:hi] - begin, patches)
            if scale == "local":
                view += 1
            plan.values[lo:hi] = views[view, layer, patch]


def bank_name(arm, layer, scale):
    return f"{arm}_{scale}_{layer}"


def finish_bank(plans, cfg, key, device):
    arrays, audit = {}, []
    for (arm, layer, scale), plan in plans.items():
        images = plan.pool_size // plan.tokens_per_image
        seed = stable_seed(cfg["seed"], key, images, layer, scale, "coreset")
        selected = np.sort(select_indices(plan.values, plan.budget, "coreset", seed,
                                          len(plan.positions), cfg["projection_dim"], device))
        name = bank_name(arm, layer, scale)
        arrays[name] = plan.values[selected]
        arrays[name + "_indices"] = plan.positions[selected]
        image_counts = np.bincount(arrays[name + "_indices"] // plan.tokens_per_image,
                                   minlength=plan.pool_size // plan.tokens_per_image)
        audit.append(dict(arm=arm, layer=cfg["layers"][layer], scale=scale, raw=plan.pool_size,
                          candidates=len(plan.positions), kept=len(selected), image_counts=image_counts.tolist()))
    return arrays, audit


@torch.inference_mode()
def nearest_delta(q, normalized_bank, query_chunk, bank_chunk):
    """Exact FP32 normalized cosine 1-NN; strict updates preserve earliest ties."""
    chunks = []
    for start in range(0, len(q), query_chunk):
        values = q[start:start + query_chunk]
        best = values.new_full((len(values),), -torch.inf)
        best_idx = torch.zeros(len(values), dtype=torch.long, device=q.device)
        for offset in range(0, len(normalized_bank), bank_chunk):
            score, index = (values @ normalized_bank[offset:offset + bank_chunk].T).max(1)
            best_idx = torch.where(score > best, index + offset, best_idx)
            best = torch.maximum(score, best)
        chunks.append(values - normalized_bank[best_idx])
    return torch.cat(chunks)


@torch.inference_mode()
def residual_views(views, pools, projection, cfg):
    side = cfg["image_size"] // cfg["patch_size"]
    patches, layers = side ** 2, len(cfg["layers"])
    expected = (5, layers, patches, cfg["input_dim"])
    if tuple(views.shape) != expected or not torch.isfinite(views).all():
        raise ValueError(f"Expected finite five-view DINO tokens: {expected}")
    residual = views.new_empty((5, layers, cfg["feature_dim"], side, side), dtype=torch.float32)
    distance = views.new_empty((5, layers, side, side), dtype=torch.float32)
    four = torch.empty_like(distance)
    for layer in range(layers):
        for scale, indices in (("global", [0]), ("local", [1, 2, 3, 4])):
            q = normalize(views[indices, layer].reshape(-1, cfg["input_dim"]).float(), dim=-1)
            shape = (len(indices), side, side)
            delta = nearest_delta(q, pools[bank_name("core", layer, scale)], cfg["query_chunk"], cfg["bank_chunk"])
            residual[indices, layer] = (delta @ projection).reshape(*shape, -1).permute(0, 3, 1, 2)
            distance[indices, layer] = delta.norm(dim=-1).reshape(shape)
            delta_four = nearest_delta(q, pools[bank_name("four", layer, scale)], cfg["query_chunk"], cfg["bank_chunk"])
            four[indices, layer] = delta_four.norm(dim=-1).reshape(shape)
    return residual.to(torch.float16), distance, four
