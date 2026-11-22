"""PatchCore-style normal memory for the unchanged DINO five-view geometry.

No target masks, learned heads, residual fitting, or online memory updates.
Selection is approximate k-center on projected *candidates*; search uses the
selected original normalized DINO vectors and exact chunked Euclidean 1-NN.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
import torch
from torch.nn import functional as F

from tools.residual_text import fuse_views

METHODS = (
    dict(id="v1_visual", title="v1 残差＋Flow · 4张", references=4, sampler="baseline"),
    dict(id="v1_full", title="v1 残差＋Flow＋文本 · 4张", references=4, sampler="baseline"),
    dict(id="mem4_dense", title="HR 正常距离 · 原4张全库", references=4, sampler="dense"),
    dict(id="mem4_coreset", title="HR 正常距离 · 原4张 coreset", references=4, sampler="coreset"),
    dict(id="memN_random", title="HR 正常距离 · 扩展正常图 random", references="more", sampler="random"),
    dict(id="memN_coreset", title="HR 正常距离 · 扩展正常图 coreset", references="more", sampler="coreset"),
)
MEMORY_METHODS = METHODS[2:]


def stable_seed(*values):
    return int(hashlib.sha256(repr(values).encode()).hexdigest()[:8], 16)


def budget_sizes(budget, global_count, local_count):
    if budget < 2 or min(global_count, local_count) < 1:
        raise ValueError("Need >=2 vectors and nonempty global/local pools")
    # Same 1:4 budget for all compared coreset/random arms.
    global_budget = min(global_count, max(1, round(budget/5)))
    local_budget = min(local_count, max(1, budget-global_budget))
    return global_budget, local_budget


@torch.inference_mode()
def select_indices(features, count, sampler, seed, candidate_limit, projection_dim, device):
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    if x.ndim != 2 or not len(x) or not torch.isfinite(x).all() or (x.norm(dim=1) < 1e-8).any():
        raise ValueError("Expected finite nonzero normal patch vectors")
    if count < 1 or candidate_limit < count or projection_dim < 1:
        raise ValueError("Candidate limit must cover the requested memory budget")
    count = min(count, len(x))
    rng = np.random.default_rng(seed)
    candidates = np.sort(rng.choice(len(x), min(len(x), candidate_limit), replace=False))
    if sampler == "random":
        selected = candidates[rng.choice(len(candidates), count, replace=False)]
    elif sampler == "coreset":
        if count == len(candidates):
            return candidates.astype(np.int64)
        projection = torch.randn(x.shape[1], min(projection_dim, x.shape[1]),
                                 generator=torch.Generator().manual_seed(seed))
        projection = projection.to(device)/math.sqrt(projection.shape[1])
        z = F.normalize(x[candidates], dim=-1) @ projection
        norms = z.square().sum(1)
        center = z.mean(0)
        distances = (norms+center.square().sum()-2*(z@center)).clamp_min_(0)
        used = torch.zeros(len(candidates), dtype=torch.bool, device=device)
        indices = []
        for _ in range(count):
            index = int(distances.masked_fill(used, -1).argmax())
            indices.append(index)
            used[index] = True
            distance = (norms+norms[index]-2*(z@z[index])).clamp_min_(0)
            torch.minimum(distances, distance, out=distances)
        selected = candidates[indices]
    else:
        raise ValueError("Sampler must be random or coreset")
    return np.asarray(selected, np.int64)


@torch.inference_mode()
def make_bank(normal_views, method, cfg, seed, device):
    # [normal images, five views, layers, tokens, original channels]
    x = torch.as_tensor(normal_views)
    if x.ndim != 5 or x.shape[1] != 5 or not torch.isfinite(x).all():
        raise ValueError("Expected five original DINO feature views for every normal image")
    count = 4 if method["references"] == 4 else len(x)
    if len(x) < count:
        raise ValueError("Original four references must be retained")
    x = x[:count]
    arrays, audit = {}, []
    for layer in range(x.shape[2]):
        pools = (x[:, 0, layer].reshape(-1, x.shape[-1]), x[:, 1:, layer].reshape(-1, x.shape[-1]))
        sizes = budget_sizes(cfg["bank_budget"], *[len(pool) for pool in pools])
        for scale, pool, size in zip(("global", "local"), pools, sizes):
            if method["sampler"] == "dense":
                indices = np.arange(len(pool), dtype=np.int64)
            else:
                # random and coreset use the SAME candidate universe and seed.
                indices = select_indices(pool, size, method["sampler"],
                    stable_seed(seed, count, layer, scale), cfg["candidate_limit"], cfg["projection_dim"], device)
            arrays[f"{scale}_{layer}"] = F.normalize(pool[indices].float(), dim=-1).numpy().astype(np.float16)
            arrays[f"{scale}_indices_{layer}"] = indices
            origins = indices//(x.shape[3]*(1 if scale == "global" else 4))
            audit.append(dict(layer=layer, scale=scale, candidates=len(pool), selected=len(indices),
                              selection_candidates=len(pool) if method["sampler"] == "dense" else min(len(pool), cfg["candidate_limit"]),
                              source_image_counts=np.bincount(origins, minlength=count).tolist()))
    return arrays, audit


@torch.inference_mode()
def nearest_distance(query, bank, query_chunk=128, bank_chunk=4096):
    if query.ndim != 2 or bank.ndim != 2 or query.shape[1] != bank.shape[1] or not len(bank):
        raise ValueError("Invalid query/memory geometry")
    if min(query_chunk, bank_chunk) < 1:
        raise ValueError("Search chunks must be positive")
    q, b = F.normalize(query.float(), dim=-1), F.normalize(bank.float(), dim=-1)
    if not torch.isfinite(q).all() or not torch.isfinite(b).all():
        raise ValueError("Nonfinite search vectors")
    result = []
    bn = b.square().sum(-1)
    for start in range(0, len(q), query_chunk):
        values = q[start:start+query_chunk]
        qn = values.square().sum(-1, keepdim=True)
        best = torch.full((len(values),), torch.inf, device=q.device)
        for offset in range(0, len(b), bank_chunk):
            distances = (qn+bn[offset:offset+bank_chunk]-2*values@b[offset:offset+bank_chunk].T).clamp_min_(0)
            best = torch.minimum(best, distances.min(1).values)
        result.append(best.sqrt())
    return torch.cat(result)


@torch.inference_mode()
def score_views(query_views, boxes, bank, cfg, device):
    x = torch.as_tensor(query_views, dtype=torch.float32, device=device)
    side = cfg["image_size"]//cfg["patch_size"]
    if tuple(x.shape) != (5, len(cfg["layers"]), side*side, cfg["input_dim"]):
        raise ValueError("HR scoring requires one global and all four local views")
    scores = torch.zeros((5, side*side), device=device)
    for layer in range(len(cfg["layers"])):
        for scale, views in (("global", [0]), ("local", range(1, 5))):
            memory = torch.as_tensor(bank[f"{scale}_{layer}"], device=device)
            for view in views:
                scores[view] += nearest_distance(x[view, layer], memory, cfg["query_chunk"], cfg["bank_chunk"])
    scores /= len(cfg["layers"])
    maps = scores.reshape(1, 5, 1, side, side)
    coordinates = torch.as_tensor(boxes, dtype=torch.float32, device=device)[None]
    return fuse_views(maps, coordinates, cfg["eval_size"], True, cfg["high_weight"])[0, 0].cpu().numpy()


def image_diagnosis(values, truth, label, image_threshold, pixel_threshold):
    # Native pixel metrics use strict >, so pixel diagnostics follow that rule.
    predicted = values > pixel_threshold
    tp = int((predicted & truth).sum())
    fp = int((predicted & ~truth).sum())
    positive = int(truth.sum())
    negative = int((~truth).sum())
    score = float(values.max())
    detected = score > image_threshold
    localized = bool(label and positive)
    return dict(outcome=("TP" if label else "FP") if detected else ("FN" if label else "TN"),
        score=score, margin=score-image_threshold, image_threshold=image_threshold, pixel_threshold=pixel_threshold,
        dice=2*tp/(positive+tp+fp) if localized else None,
        iou=tp/(positive+fp) if localized else None, recall=tp/positive if localized else None,
        background_fpr=fp/negative if negative else None, gt_fraction=positive/truth.size,
        empty_anomaly_mask=bool(label and not positive))
