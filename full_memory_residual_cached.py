#!/usr/bin/env python3
"""Opt-in device cache for the v1 worker, with its sealed files left unchanged."""

from contextlib import contextmanager
import errno
import hashlib
import math
import os
from pathlib import Path
import shutil
import signal
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.functional import normalize

import full_memory_residual_experiment as experiment
import tools.full_memory_residual as retrieval

GIB = 1024**3
SEARCH_WORKSPACE = 3 * GIB // 4


def cache_budget(free, total, limit, reserve, target=0):
    capacity = min(limit, free - reserve)
    if target:
        # Measure after releasing idle allocator blocks and before warming the bank.
        # Account for the model, CUDA context, other jobs and search workspace.
        capacity = min(capacity, target - (total - free) - SEARCH_WORKSPACE)
    return max(0, capacity)


class ScratchBank:
    """Disposable verified local copies; the canonical bank always stays in WORK_DIR."""

    def __init__(self, directory):
        self.root = Path(directory).resolve(strict=True) if directory else None
        self.temp = None
        self.pools = {}

    def clear(self):
        for array in self.pools.values():
            # The v1 retrieval copies chunks before conversion to Torch; no
            # tensor owns/views any of these temporary memory maps.
            array._mmap.close()
        self.pools = {}
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None

    def stage(self, pools, hashes):
        files = {key: Path(pool.filename) for key, pool in pools.items()}
        size = sum(src.stat().st_size for src in files.values())
        if shutil.disk_usage(self.root).free < size + 2 * GIB:
            print(f"Local bank cache skipped: need {size/GIB:.2f} GiB plus 2 GiB reserve in {self.root}", flush=True)
            return pools
        try:
            self.temp = TemporaryDirectory(dir=self.root, prefix="sra-full-bank-")
            for key, src in files.items():
                dst = Path(self.temp.name) / src.name
                digest = hashlib.sha256()
                with src.open("rb") as reader, dst.open("wb") as writer:
                    for block in iter(lambda: reader.read(8 * 1024**2), b""):
                        writer.write(block)
                        digest.update(block)
                if digest.hexdigest() != hashes[src.name]:
                    raise ValueError(f"Bank changed during local staging: {src}")
                self.pools[key] = np.load(dst, mmap_mode="r", allow_pickle=False)
        except BaseException as error:
            self.clear()
            if isinstance(error, OSError) and error.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
                print("Local bank cache ran out of space; using the canonical bank", flush=True)
                return pools
            raise
        print(f"Local bank cache: {size/GIB:.2f} GiB staged and verified in {self.root}", flush=True)
        return self.pools


class BankCache:
    """Hold unchanged FP32 matching blocks for a single category on one worker."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.tag, self.capacity, self.used = None, 0, 0
        self.limits, self.blocks = {}, {}
        self.reported = False

    def reset(self, tag, pools, capacity):
        self.clear()
        self.tag = tag
        sizes = {id(pool): int(pool.size) * 4 for pool in pools.values()}
        total = sum(sizes.values())
        self.capacity = min(capacity, total)
        if total:
            # Split the budget across layer/scale pools. Never let the first
            # layer claim all of it; excess blocks are still searched exactly.
            self.limits = {k: self.capacity * size // total for k, size in sizes.items()}

    def block(self, query, pool, start, end):
        size = (end - start) * pool.shape[1] * 4
        pool_id = id(pool)
        key = (pool_id, start, end)
        saved = self.blocks.get(key)
        if saved is not None:
            return saved
        copied = np.array(pool[start:end], copy=True)
        normal = normalize(torch.from_numpy(copied).to(query.device, torch.float32), dim=-1)
        if self.limits.get(pool_id, 0) >= size:
            self.blocks[key] = normal
            self.limits[pool_id] -= size
            self.used += size
        return normal

    @torch.inference_mode()
    def match(self, query, pool, prefix, query_chunk, bank_chunk):
        # Keep the sealed v1 normalization, block boundaries, FP32 GEMMs,
        # prefix-only control and strict tie behavior. Only the bank loader differs.
        if (query.ndim != 2 or pool.ndim != 2 or query.shape[1] != pool.shape[1]
                or not 0 < prefix <= len(pool) or min(query_chunk, bank_chunk) < 1):
            raise ValueError("Invalid full-bank retrieval geometry")
        query = normalize(query.float(), dim=-1)
        best = query.new_full((len(query),), -torch.inf)
        best_four = best.clone()
        nearest = torch.empty_like(query)
        nearest_four = torch.empty_like(query)
        for begin, end, shared in ((0, prefix, True), (prefix, len(pool), False)):
            for start in range(begin, end, bank_chunk):
                normal = self.block(query, pool, start, min(start + bank_chunk, end))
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


@contextmanager
def cached_retrieval(limit, reserve, target=0, scratch_dir=None):
    """Install a cache for this worker only; leave hashed v1 source untouched."""
    cache = BankCache()
    scratch = ScratchBank(scratch_dir)
    same_fs_warned = False
    native_bank, native_views, native_match = experiment.bank_for, experiment.residual_views, retrieval.match_pool

    def category_bank(root, cfg, key, refs, extractor):
        nonlocal same_fs_warned
        device = extractor.device
        had_cache = cache.used > 0
        cache.clear()
        scratch.clear()
        if had_cache:
            torch.cuda.empty_cache()
        pools = native_bank(root, cfg, key, refs, extractor)
        if device.type == "cuda":
            if target:
                torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(device)
            capacity = cache_budget(free, total, limit, reserve, target)
            if scratch.root is not None and capacity < sum(int(pool.size) * 4 for pool in pools.values()):
                if scratch.root.stat().st_dev != root.stat().st_dev:
                    index = root / "banks" / "__".join(key) / "index.json"
                    pools = scratch.stage(pools, experiment.heat.read_json(index)["files"])
                elif not same_fs_warned:
                    print("Local bank cache skipped: scratch and WORK_DIR are on the same filesystem", flush=True)
                    same_fs_warned = True
            cache.reset("/".join(key), pools, capacity)
            print(f"GPU bank cache {cache.tag}: budget={cache.capacity/GIB:.2f} GiB "
                  f"(target={target/GIB:.2f}, baseline={(total-free)/GIB:.2f}, reserve={reserve/GIB:.2f})", flush=True)
        return pools

    def match(query, pool, prefix, query_chunk, bank_chunk):
        if not cache.capacity:
            return native_match(query, pool, prefix, query_chunk, bank_chunk)
        return cache.match(query, pool, prefix, query_chunk, bank_chunk)

    def views(tokens, pools, projection, cfg):
        try:
            result = native_views(tokens, pools, projection, cfg)
        except torch.cuda.OutOfMemoryError:
            if not cache.capacity:
                raise
        else:
            if cache.tag and not cache.reported:
                free, total = torch.cuda.mem_get_info(tokens.device)
                print(f"GPU bank cache {cache.tag}: resident={cache.used/GIB:.2f} GiB "
                      f"in {len(cache.blocks)} blocks; card used={(total-free)/GIB:.2f} GiB", flush=True)
                cache.reported = True
            return result
        print(f"GPU bank cache {cache.tag}: CUDA OOM; retrying this category in v1 streaming mode", flush=True)
        cache.clear()
        torch.cuda.empty_cache()
        return native_views(tokens, pools, projection, cfg)

    try:
        experiment.bank_for, experiment.residual_views = category_bank, views
        retrieval.match_pool = match
        yield
    finally:
        experiment.bank_for, experiment.residual_views = native_bank, native_views
        retrieval.match_pool = native_match
        cache.clear()
        scratch.clear()


def gib_env(name, default):
    value = float(os.environ.get(name) or default)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, nonnegative number of GiB")
    return int(value * GIB)


def stop_worker(signum, _frame):
    # Let the context clean up its node-local staging files on a normal stop.
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_worker)
    with cached_retrieval(gib_env("GPU_BANK_CACHE_GIB", 14), gib_env("GPU_BANK_RESERVE_GIB", 4),
                          gib_env("GPU_TARGET_GIB", 0), os.environ.get("BANK_LOCAL_SCRATCH")):
        experiment.main()
