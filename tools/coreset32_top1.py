"""Train two Coreset32 alignment heads with a shared, frozen feature stream."""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
import shutil

import torch

import full_memory_residual_experiment as frozen
import render_four_dataset_heatmaps as heat
from tools.text_ablation import MODES, TextMatcher, evaluation_truth


HEADS = ("hard", "anneal")


def temperature(epoch, epochs):
    """Epochs are one-based. The second half uses exact signed maxima."""
    if not 1 <= epoch <= epochs or epochs < 2:
        raise ValueError("Need at least two epochs for soft-to-hard training")
    warm = epochs // 2
    return .2 * .1 ** ((epoch - 1) / max(1, warm - 1)) if epoch <= warm else 0.


def pair_scores(model, residual):
    # First reduce layers, then choose a single text direction per patch.
    # The original loss also uses the unnormalized per-layer projection norm.
    values, norms = [], []
    for k, projector in enumerate(model.projectors):
        z = projector(residual[:, :, k].permute(0, 1, 3, 4, 2))
        values.append((z @ model.directions.T).permute(0, 1, 4, 2, 3))
        norms.append(z.norm(dim=-1))
    return torch.stack(values).mean(0), torch.stack(norms, 2)


def reduce_pairs(scores, tau=0.):
    if scores.ndim != 5 or scores.shape[2] != 24 or not math.isfinite(tau) or tau < 0:
        raise ValueError("Expected 24 signed direction logits and nonnegative temperature")
    if tau == 0.:
        # max (not abs or amax) routes a tie to the first matching direction.
        return scores.max(dim=2, keepdim=True).values
    return ((scores / tau).softmax(dim=2) * scores).sum(dim=2, keepdim=True)


class TopOne(TextMatcher):
    def __init__(self, cfg, states):
        super().__init__(len(cfg["layers"]), cfg["feature_dim"], states, MODES["T3"], cfg["hidden"])
        self.tau = 0.

    def forward(self, residual):
        scores, norms = pair_scores(self, residual)
        return reduce_pairs(scores, self.tau if self.training else 0.), norms


def heads(cfg, states, device):
    result = {}
    for key in HEADS:
        torch.manual_seed(cfg["seed"])
        result[key] = TopOne(cfg, states).to(device)
    return result


def quality(masks, maps, categories, fpr):
    point = frozen.scores.metric_point(masks, maps, categories, fpr)
    q = frozen.quality(point)
    if not math.isfinite(q):
        raise ValueError("Nonfinite VisA validation score")
    return dict(P_AP=point["P_AP"], PRO_exact=point["PRO_exact"], quality=q)


@torch.inference_mode()
def validate(models, loader, cfg, scale, calibration, device, masks):
    size = cfg["selection_size"]
    maps = {name: [] for name in models}
    for model in models.values():
        model.eval()
    for batch in loader:
        residual = frozen.scores.scaled_residual({"residual": batch["residual"].to(device)}, scale, "HR")
        channels = [batch["distance"].to(device).mean(2, keepdim=True)]
        for model in models.values():
            score, _ = model(residual)
            channels.append(frozen.scores.apply_calibration(score, calibration).clamp_min(0))
        stitched = frozen.fuse_views(torch.cat(channels, 2), batch["boxes"], size, True, cfg["high_weight"])
        for i, name in enumerate(models, 1):
            maps[name].extend((stitched[:, 0] + .05 * stitched[:, i]).cpu().numpy())
    categories = [r["category"] for r in loader.dataset.rows]
    return {k: quality(masks, values, categories, cfg["pixel_fpr"]) for k, values in maps.items()}


def loader_workers(cfg, workers):
    # Each decoded FP32 residual batch can exceed a container's entire /dev/shm.
    if workers and Path("/dev/shm").is_dir():
        grid = cfg["image_size"] // cfg["patch_size"]
        batch_bytes = cfg["batch_size"] * 5 * grid**2 * 4 * (
            len(cfg["layers"]) * (cfg["feature_dim"] + 2) + 1)
        safe = max(0, shutil.disk_usage("/dev/shm").free // (2*batch_bytes) - 1)
        if safe < workers:
            print(f"Shared memory limit: reducing VisA data workers from {workers} to {safe}")
            workers = safe
    return workers


def fit(work, cfg, states, decision, train_data, val_data, identity, device, workers):
    """One loader for both independent optimizers. Resume at complete epoch boundaries."""
    epochs = cfg["epochs"]
    temperature(1, epochs)
    if (not train_data.rows or not val_data.rows or
            any(r["partition"] != part or r["dataset"] != "visa" or r["id"] in cfg["calibration_ids"]
                for data, part in ((train_data, "train"), (val_data, "val")) for r in data.rows)):
        raise ValueError("Only VisA TRAIN and held-out VAL may enter head fitting")
    models = heads(cfg, states, device)
    scale = torch.tensor(decision["rms"], dtype=torch.float32, device=device)
    steps = math.ceil(len(train_data) / cfg["batch_size"]) * epochs

    def multiplier(step):
        return .05 + .95 * (1 + math.cos(math.pi * min(step, steps) / steps)) / 2

    opts = {k: torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=.01) for k, m in models.items()}
    sched = {k: torch.optim.lr_scheduler.LambdaLR(o, multiplier) for k, o in opts.items()}
    last = work / "training" / "last.pt"
    history, best = [], {}
    if last.exists():
        saved = frozen.read_torch(last)
        if saved["identity"] != identity:
            raise ValueError("Training checkpoint does not belong to this run")
        history, best = saved["history"], saved["best"]
        for k, model in models.items():
            model.load_state_dict(saved[k]["state"])
            opts[k].load_state_dict(saved[k]["optimizer"])
            sched[k].load_state_dict(saved[k]["scheduler"])
        print(f"Restored both heads after epoch {len(history)}")
    masks = [evaluation_truth(r, cfg["selection_size"])[0] for r in val_data.rows]
    # Match the sealed batch order and seed. Keep I/O workers bounded on network storage.
    workers = loader_workers(cfg, workers)
    loader_args = dict(batch_size=cfg["batch_size"], num_workers=workers, pin_memory=device.type == "cuda")
    if workers:
        loader_args["prefetch_factor"] = 1
    val_loader = torch.utils.data.DataLoader(val_data, shuffle=False, **loader_args)
    for epoch in range(len(history) + 1, epochs + 1):
        torch.manual_seed(cfg["seed"] + 100003 * epoch)
        generator = torch.Generator().manual_seed(cfg["seed"] + epoch - 1)
        batches = torch.utils.data.DataLoader(train_data, shuffle=True, generator=generator, **loader_args)
        losses = dict.fromkeys(models, 0.)
        for key, model in models.items():
            model.train()
            model.tau = temperature(epoch, epochs) if key == "anneal" else 0.
        for step, batch in enumerate(batches, 1):
            residual = frozen.scores.scaled_residual({"residual": batch["residual"].to(device)}, scale, "HR")
            coverage = batch["coverage"].to(device)
            for key, model in models.items():
                opts[key].zero_grad(set_to_none=True)
                loss = frozen.text_loss(model, residual, coverage, beta=cfg["high_weight"])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite VisA {key} loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opts[key].step()
                sched[key].step()
                losses[key] += float(loss.detach()) * len(residual)
            if step == 1 or step % 100 == 0 or step == len(batches):
                print(f"VisA epoch {epoch}/{epochs}, batch {step}/{len(batches)}, "
                      f"tau={models['anneal'].tau:.4f}")
        points = validate(models, val_loader, cfg, scale, decision["text_calibration"], device, masks)
        record = {"epoch": epoch}
        for key, model in models.items():
            point = points[key]
            # The annealed snapshot must have actually received hard-max gradients.
            eligible = model.tau == 0.
            if eligible and (key not in best or point["quality"] > best[key]["quality"]):
                best[key] = dict(epoch=epoch, quality=point["quality"],
                                 state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            record[key] = dict(**point, loss=losses[key]/len(train_data), tau=model.tau, eligible=eligible)
            print(f"VisA VAL {key} epoch={epoch} loss={record[key]['loss']:.5f} "
                  f"Q={point['quality']:.6f}, selectable={eligible}")
        history.append(record)
        states_now = {k: dict(state=m.state_dict(), optimizer=opts[k].state_dict(),
                              scheduler=sched[k].state_dict()) for k, m in models.items()}
        frozen.save_torch(last, dict(identity=identity, history=history, best=best, **states_now))
        heat.write_json(last.parent / "history.json", history)
    snapshots = {}
    for key in models:
        path = last.parent / (key + ".pt")
        if not path.exists():
            frozen.save_torch(path, dict(identity=identity, **best[key]))
        saved = frozen.read_torch(path)
        if (saved["identity"] != identity or saved["epoch"] != best[key]["epoch"] or
                any(not torch.equal(t, saved["state"][k]) for k, t in best[key]["state"].items())):
            raise ValueError(f"Selected checkpoint changed for {key}")
        snapshots[key] = dict(epoch=best[key]["epoch"], sha=heat.sha256(path))
    return dict(identity=identity, snapshots=snapshots, history=history)


@torch.inference_mode()
def all_heads(models, batch, scale):
    x = frozen.scores.scaled_residual(batch, scale, "HR")
    return torch.cat([pair_scores(model, x)[0] for model in models], dim=2)


@contextmanager
def joint_readout():
    """Reuse the sealed 4090 nearest-neighbour code and release hooks even after OOM."""
    def readout(models, kind, batch, scale, variant, calibration):
        if (kind, variant) != ("text", "HR"):
            raise ValueError("Expected five-view text readout")
        return all_heads(models, batch, scale)

    previous = frozen.scores.calibrated_map
    try:
        frozen.scores.calibrated_map = readout
        yield
    finally:
        frozen.scores.calibrated_map = previous
