import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from full_memory_residual_cached import BankCache, GIB, ScratchBank, cache_budget
from tools.full_memory_residual import match_pool


class BankCacheTests(unittest.TestCase):
    def test_card_target_accounts_for_existing_use_and_reserve(self):
        self.assertEqual(cache_budget(22 * GIB, 24 * GIB, 14 * GIB, 4 * GIB, 10 * GIB), 29 * GIB // 4)
        self.assertEqual(cache_budget(3 * GIB, 24 * GIB, 14 * GIB, 4 * GIB, 10 * GIB), 0)
        self.assertEqual(cache_budget(6 * GIB, 24 * GIB, 14 * GIB, 4 * GIB), 2 * GIB)

    def test_local_staging_validates_bytes_and_preserves_canonical_bank(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            canonical = root / "local_0.npy"
            np.save(canonical, np.arange(12, dtype=np.float16).reshape(3, 4))
            digest = hashlib.sha256(canonical.read_bytes()).hexdigest()
            try:
                remote = {"layer": np.load(canonical, mmap_mode="r")}
                scratch = ScratchBank(root)
                with patch("full_memory_residual_cached.shutil.disk_usage") as usage:
                    usage.return_value.free = 0
                    self.assertIs(scratch.stage(remote, {}), remote)
                    usage.return_value.free = 4 * GIB
                    staged = scratch.stage(remote, {canonical.name: digest})
                    local = Path(staged["layer"].filename)
                    self.assertNotEqual(local, canonical)
                    np.testing.assert_array_equal(staged["layer"], remote["layer"])
                    scratch.clear()
                    self.assertFalse(local.exists())
                    self.assertTrue(canonical.is_file())
                    with self.assertRaisesRegex(ValueError, "Bank changed during local staging"):
                        scratch.stage(remote, {canonical.name: "bad-checksum"})
                    self.assertEqual(list(root.iterdir()), [canonical])
            finally:
                remote["layer"]._mmap.close()

    def check_matches(self, device):
        rng = np.random.default_rng(73)
        normal = rng.normal(size=(43, 64)).astype(np.float16)
        normal[21] = normal[3]
        query = torch.from_numpy(np.stack([normal[21], normal[-1], normal[35], normal[9]])).to(device)
        total_bytes = normal.size * 4
        for limit in (0, total_bytes // 3, total_bytes):
            cache = BankCache()
            cache.reset("toy/class", {"local": normal}, limit)
            for _ in range(2):
                expected = match_pool(query, normal, 8, 3, 7)
                actual = cache.match(query, normal, 8, 3, 7)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual, expected)))
                self.assertLessEqual(cache.used, limit)
            if limit:
                self.assertGreater(cache.used, 0)
                self.assertIs(cache.block(query, normal, 0, 7), cache.block(query, normal, 0, 7))
            if limit == total_bytes:
                self.assertEqual(cache.used, total_bytes)
            cache.reset("toy/next", {"local": normal}, 0)
            self.assertFalse(cache.blocks)
            self.assertEqual(cache.used, 0)

    def test_cpu_streaming_partial_and_full_residency(self):
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            self.check_matches(torch.device("cpu"))
        finally:
            torch.set_num_threads(old_threads)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_fp32_matches_streaming_bit_for_bit(self):
        self.check_matches(torch.device("cuda:0"))


if __name__ == "__main__":
    unittest.main()
