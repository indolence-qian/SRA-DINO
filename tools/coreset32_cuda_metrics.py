"""Exact pixel metrics sharing a single on-device sort per method and class."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from tools.text_ablation import EVALUATION


def _regions(masks, maps, threshold):
    """Encode component sizes once for both PRO weights and small-region recall."""
    sizes = np.zeros(masks.shape, dtype=np.int32)
    positives = tp = fp = small = hits = 0
    for mask, values, out in zip(masks, maps, sizes):
        predicted = values > threshold
        if not mask.any():
            fp += int(predicted.sum())
            continue
        count, ids = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        areas = np.bincount(ids.ravel(), minlength=count)
        covered = np.bincount(ids[predicted], minlength=count)
        areas[0] = 0
        out[:] = areas[ids]
        positives += int(areas.sum())
        tp += int(covered[1:].sum())
        fp += int(covered[0])
        tiny = areas[1:] <= mask.size * .001
        small += int(tiny.sum())
        hits += int((tiny & (10 * covered[1:] >= areas[1:])).sum())
    negatives = masks.size - positives
    rates = dict(background_FPR_source_threshold=fp / negatives if negatives else None,
                 pixel_recall_source_threshold=tp / positives if positives else None,
                 small_components=small, small_hits_source_threshold=hits)
    return sizes, positives, rates


def _pro(fp, weighted_tp, negatives):
    """Integrate to FPR .30, interpolating only the final crossing segment."""
    cutoff = negatives * .30
    end = int(torch.searchsorted(fp, cutoff, right=True))
    # The origin is present even if the first tied group exceeds the budget.
    area = torch.trapezoid(weighted_tp[:end], fp[:end])
    width = cutoff - fp[end - 1]
    frac = width / (fp[end] - fp[end - 1])
    height = weighted_tp[end - 1] + .5 * frac * (weighted_tp[end] - weighted_tp[end - 1])
    return (area + height * width) / (cutoff * weighted_tp[-1])


def _ranking(maps, sizes, positives, device):
    negatives = maps.size - positives
    if not positives or not negatives:
        perfect = 1.0 if positives else None
        return dict(P_AUROC=None, PRO_exact=None, P_AP=perfect, F1_best=perfect)

    scores = torch.from_numpy(np.ascontiguousarray(maps).reshape(-1)).to(device)
    values, order = torch.sort(scores, descending=True)
    del scores
    areas = torch.from_numpy(sizes.reshape(-1)).to(device).index_select(0, order)
    del order
    # Consume every tie as one threshold, including the large zero plateau of
    # the positive-only text branch. Never bin, downsample or break score ties.
    ends = torch.ones_like(values, dtype=torch.bool)
    ends[:-1] = values[:-1] != values[1:]
    del values
    last = torch.nonzero(ends, as_tuple=True)[0]
    del ends

    # Keep integer counts exact above 2**24 pixels. Retain only the last rank
    # per distinct score and release full-length workspaces before integration.
    tp = torch.cumsum(areas > 0, 0, dtype=torch.int64).index_select(0, last)
    weights = areas.double().clamp_min_(1).reciprocal_().masked_fill_(areas == 0, 0.)
    del areas
    weighted = weights.cumsum(0).index_select(0, last)
    del weights
    ranks = last.double().add_(1)
    del last
    zero = ranks.new_zeros(1)
    tp = torch.cat((zero, tp.double()))
    ap = torch.dot(torch.diff(tp), tp[1:] / ranks) / positives
    f1 = 2 * (tp[1:] / (ranks + positives)).max()
    fp = torch.cat((zero, ranks.sub_(tp[1:])))
    del ranks
    auc = torch.trapezoid(tp, fp) / (positives * negatives)
    del tp
    pro = _pro(fp, torch.cat((zero, weighted)), negatives)
    return dict(P_AUROC=float(auc), PRO_exact=float(pro), P_AP=float(ap), F1_best=float(f1))


@torch.inference_mode()
def corrected_metrics(masks, maps, labels, threshold, device):
    """Match tools.text_ablation.corrected_metrics on a full category.

    NumPy inputs stay on the host for image metrics and strict threshold tests.
    The caller owns CUDA OOM recovery and can replay the same arrays on CPU.
    """
    masks, maps, labels = np.asarray(masks, bool), np.asarray(maps), np.asarray(labels, bool)
    if masks.ndim != 3 or masks.shape != maps.shape or not maps.size or not np.isfinite(maps).all():
        raise ValueError("Expected finite aligned [N,H,W] arrays")
    if labels.shape != (len(masks),):
        raise ValueError("Explicit dataset image labels required")
    sizes, positives, point = _regions(masks, maps, threshold)
    point.update(_ranking(maps, sizes, positives, device))
    scores = maps.max(axis=(1, 2))
    point.update(I_AUROC=float(roc_auc_score(labels, scores)) if labels.any() and not labels.all() else None,
                 I_AP=float(average_precision_score(labels, scores)) if labels.any() else None,
                 threshold=threshold, images=len(masks), abnormal_images=int(labels.sum()),
                 image_label_source="dataset_manifest_mask_path_presence", evaluation_protocol=EVALUATION)
    return point
