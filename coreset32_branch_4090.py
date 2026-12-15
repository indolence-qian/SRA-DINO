"""Single-GPU branch replay and exact CUDA pixel ranking. Leaves v1 unmodified."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import deque
from contextlib import contextmanager
import gc
import math
from pathlib import Path
import time

import torch

import coreset32_branch_ablation as original
import coreset32_residual_experiment as core
import full_memory_residual_experiment as frozen
import render_four_dataset_heatmaps as heat
from tools import coreset32_batched as batches
from tools import coreset32_cuda_metrics as metrics

GIB = 2**30


class Planner:
    """Choose useful batch sizes on actual pending images, without dummy allocations."""
    def __init__(self, target, maximum):
        self.target = target
        self.maximum = maximum
        self.batch = min(4, maximum)
        self.probed = False
        self.sizes = []
        self.trials = []
        self.high = 0.

    def reduce(self, n):
        if n <= 1:
            raise RuntimeError("GPU 0 cannot fit even a single image. Check other processes on GPU 0.")
        # If the bigger throughput trial fails, reuse the smaller proven size.
        tested = [t[0] for t in self.trials if t[0] < n and t[2] >= 10.]
        self.maximum = max(tested, default=max(1, n*3//4))
        self.batch = self.maximum
        self.sizes.clear()
        self.trials.clear()
        self.probed = True

    def observe(self, n, elapsed, base, allocated, reserved, budget):
        self.high = max(self.high, allocated)
        if n != self.batch:
            return  # Short category tails are not throughput trials.
        if not self.probed:
            self.probed = True
            per_image = max(.01, (allocated-base)/n)
            # Leave additional room for allocator blocks and larger kernels.
            safe = max(1, int((budget-base)/(1.30*per_image)))
            upper = min(safe, self.maximum, max(1, round((self.target-base)/per_image)))
            lower = min(upper, max(1, math.ceil((10.6-base)/per_image)))
            self.sizes = sorted({lower, upper})
            self.batch = self.sizes[0]
            print(f"Planned batches {self.sizes} images (5 views each), active target {self.target:.1f} GiB")
        elif self.sizes:
            self.trials.append((n, n/elapsed, allocated, reserved))
            if sum(t[0] == n for t in self.trials) < 2:
                return
            if n != self.sizes[-1]:
                self.batch = self.sizes[-1]
                return
            candidates = [t for t in self.trials if t[2] >= 10.] or self.trials
            rates = {k: min(t[1] for t in candidates if t[0] == k) for k in {t[0] for t in candidates}}
            self.batch = max(rates, key=rates.get)
            if self.high < 10.:
                self.batch = max(rates)
            self.sizes.clear()
            print(f"Selected {self.batch} images / {5*self.batch} views, tested rates {rates} img/s")


def configure_gpu(args):
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Run the dedicated script with GPU 0 as the only visible CUDA device.")
    free, total = torch.cuda.mem_get_info(device)
    cap = free - args.reserve_gib*GIB
    if cap < 3*GIB:
        raise RuntimeError(f"Only {free/GIB:.2f} GiB free on GPU 0. Free memory or wait for other jobs.")
    torch.cuda.set_per_process_memory_fraction(min(1., cap/total), device)
    print(f"GPU 0 {torch.cuda.get_device_name(0)} free={free/GIB:.2f}/{total/GIB:.2f} GiB, "
          f"allocator cap={cap/GIB:.2f} GiB, reserve={args.reserve_gib:.2f} GiB")
    return cap/GIB


def clean():
    gc.collect()
    torch.cuda.empty_cache()


def predict_group(rows, args, extractor, model, pools, decision, planner, cap):
    cfg, device = extractor.cfg, extractor.device
    rms = torch.tensor(decision["rms"], dtype=torch.float32, device=device)
    stream = batches.prefetch(rows, cfg, args.workers, args.max_batch)
    queue, pos = deque(), 0
    try:
        with batches.reference_kernels(extractor.model):
            while pos < len(rows):
                n = min(planner.batch, len(rows)-pos)
                while len(queue) < n:
                    queue.append(next(stream))
                torch.cuda.reset_peak_memory_stats(device)
                base = torch.cuda.memory_allocated(device)/GIB
                started = time.perf_counter()
                try:
                    values = batches.infer([queue[i] for i in range(n)], extractor, pools, model,
                                            rms, decision, args.query_chunk)
                except torch.cuda.OutOfMemoryError:
                    planner.reduce(n)
                    values = None
                if values is None:
                    # Drop the exception traceback and hook tensors before retry.
                    clean()
                    print(f"CUDA OOM at {n} images. Retry same pending rows, batch={planner.batch}")
                    continue
                elapsed = time.perf_counter()-started
                allocated = torch.cuda.max_memory_allocated(device)/GIB
                reserved = torch.cuda.max_memory_reserved(device)/GIB
                previous = planner.batch
                planner.observe(n, elapsed, base, allocated, reserved, cap)
                if previous != planner.batch:
                    torch.cuda.empty_cache()
                print(f"GPU 0 {rows[pos]['dataset']}/{rows[pos]['category']} {pos+n}/{len(rows)} "
                      f"batch={n} views={n*5} active_peak={allocated:.2f} GiB "
                      f"reserved_peak={reserved:.2f} GiB inference={n/elapsed:.2f} img/s")
                for score in values:
                    _, boxes = queue.popleft()
                    yield rows[pos], dict(scores=score, boxes=boxes), n
                    pos += 1
    finally:
        stream.close()


def cache(args, cfg, decision, rows, refs, identity):
    root, work = args.final_dir, args.work_dir
    record = work / "branch_lock.json"
    identity = dict(identity, version=2, cuda_driver=heat.sha256(__file__),
                    batched=heat.sha256(batches.__file__), ranking=heat.sha256(metrics.__file__),
                    query_chunk=args.query_chunk)
    if record.is_file():
        lock = heat.read_json(record)
        if lock["identity"] != identity or set(lock["files"]) != {r["id"] for r in rows}:
            raise ValueError("Incompatible branch cache. Use a separate WORK_DIR for the 4090 runner.")
        print("Reusing complete v2 branch cache. No DINO replay needed.")
        return lock
    if args.mode == "report":
        raise FileNotFoundError("First complete the accelerated replay with PIPELINE_MODE=run.")
    source = heat.read_json(root / "source_lock.json")
    if source["identity"] != dict(config=heat.fingerprint(cfg), decision=None):
        raise ValueError("VisA features are from a different run")
    cap = args.cap
    device = torch.device("cuda:0")
    model, _ = frozen.load_selected(root, cfg, device)
    planner = Planner(args.target_gib, args.max_batch)
    extractor, files = None, {}
    try:
        for key, group in frozen.grouped(rows).items():
            name = "__".join(key)
            paths = {r["id"]: frozen.artifact_path(work, r, "patches") for r in group}
            pending = [r for r in group if not frozen.published(paths[r["id"]], identity)]
            replay = []

            def publish(row, values, origin, count):
                path = paths[row["id"]]
                frozen.atomic_npz(path, **values)
                frozen.immutable(path.with_suffix(".json"), dict(identity=identity,
                                  sha=heat.sha256(path), origin=origin, batch=count))

            for row in pending:
                path = frozen.artifact_path(root, row, "source")
                if row["partition"] == "eval" or not path.is_file():
                    if row["partition"] != "eval":
                        print(f"VisA {row['id']} missing source features, replaying original snapshot")
                    replay.append(row)
                else:
                    data = frozen.artifact_read(path, source["files"][row["id"]])
                    publish(row, original.patch_scores(data, model, decision, device), "source_cache", 1)
            if len(pending) > len(replay):
                print(f"VisA {name}: reused {len(pending)-len(replay)} frozen source features")
            if replay:
                if extractor is None:
                    if frozen.backbone_hash(args.dino_repo_dir) != cfg["backbone_code"]:
                        raise ValueError("DINO implementation differs from the frozen run")
                    runtime = dict(cfg, dino_repo_dir=str(args.dino_repo_dir), dino_weights=str(args.dino_weights))
                    extractor = frozen.FrozenDinoExtractor(runtime, device)
                for filename in ("index.json", "coreset.npz"):
                    original.final.required(root / "banks" / name / filename)
                pools = core.bank_for(root, cfg, key, refs[name], extractor)
                for row, values, n in predict_group(replay, args, extractor, model, pools, decision, planner, cap):
                    publish(row, values, "frozen_batched_replay", n)
                del pools
            for rid, path in paths.items():
                files[rid] = heat.read_json(path.with_suffix(".json"))["sha"]
    finally:
        if extractor is not None:
            extractor.close()
    print(f"New DINO replay active peak {planner.high:.2f} GiB")
    if 0 < planner.high < 10:
        print("Below 10 GiB for this run. Check free memory, batch cap and remaining category sizes.")
    lock = dict(identity=identity, files=files)
    frozen.immutable(record, lock)
    return lock


@contextmanager
def accelerated():
    # Match core.runtime's scoped dependency substitution. Keep every v1
    # source byte and identity intact so previous jobs can still resume.
    reference_cache = original.cache_patches
    reference_metrics = frozen.corrected_metrics
    device = torch.device("cuda:0")

    def replay(*args):
        lock = cache(*args)
        if torch.cuda.is_initialized():
            clean()
        return lock

    def rank(masks, maps, labels, threshold):
        torch.cuda.reset_peak_memory_stats(device)
        try:
            point = metrics.corrected_metrics(masks, maps, labels, threshold, device)
        except torch.cuda.OutOfMemoryError:
            point = None
        if point is None:
            clean()
            print("GPU 0 ranking exceeded available memory. Using original exact CPU evaluation for this method.")
            return reference_metrics(masks, maps, labels, threshold)
        peak = torch.cuda.max_memory_allocated(device)/GIB
        print(f"GPU 0 pixel ranking: {maps.size:,} pixels, active_peak={peak:.2f} GiB")
        return point

    try:
        original.cache_patches = replay
        frozen.corrected_metrics = rank
        yield
    finally:
        original.cache_patches = reference_cache
        frozen.corrected_metrics = reference_metrics


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("final-dir", "work-dir", "dino-repo-dir", "dino-weights"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--mode", choices=("run", "report"), default="run")
    parser.add_argument("--sample-fraction", type=float, default=.1)
    parser.add_argument("--max-side", type=int, default=384)
    parser.add_argument("--target-gib", type=float, default=15.)
    parser.add_argument("--reserve-gib", type=float, default=3.)
    parser.add_argument("--max-batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--query-chunk", type=int, default=8192)
    args = parser.parse_args()
    if not (1 <= args.max_batch <= 128 and 1 <= args.workers <= 32 and 1 <= args.query_chunk <= 32768
            and 1 <= args.target_gib <= 24 and 1 <= args.reserve_gib <= 20):
        parser.error("Invalid batch, worker count, query chunk, target or reserve")
    if args.mode == "run":
        args.cap = configure_gpu(args)
    with accelerated():
        original.run(args)


if __name__ == "__main__":
    main()
