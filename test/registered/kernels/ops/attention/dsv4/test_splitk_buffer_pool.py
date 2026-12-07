"""SplitKBufferPool caches split-K partials only under CUDA graph capture, within SGLANG_SPLITK_POOL_MAX_MB."""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.triton_sparse_decode.triton_mla_kernels_decode_fused import (
    SplitKBufferPool,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, stage="stage-b", runner_config="1-gpu-small-amd-mi35x")

H_Q, D_V = 16, 512
# (split_k, total_tokens): 3.8 MB and 6.0 MB of float32 partials, 9.8 MB together.
SMALL, LARGE = (20, 6), (4, 48)


def tensor_bytes(buffers) -> int:
    return sum(
        t.numel() * t.element_size()
        for t in (buffers["partial_output"], buffers["partial_lse"])
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graph capture needs a GPU")
class TestSplitKBufferPool(CustomTestCase):
    def setUp(self):
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.graphs = []
        SplitKBufferPool.clear()
        self.addCleanup(SplitKBufferPool.clear)

    def capture(self, *shapes):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            buffers = [
                SplitKBufferPool.get_buffers(split_k, tokens, H_Q, D_V, self.device)
                for split_k, tokens in shapes
            ]
            for b in buffers:
                b["partial_lse"].zero_()
        # The graph replays into the pooled buffers, so it lives as long as the test.
        self.graphs.append(graph)
        return buffers

    def eager(self, shape):
        return SplitKBufferPool.get_buffers(*shape, H_Q, D_V, self.device)

    def test_capture_under_limit_counts_allocated_bytes_once(self):
        """The running total is what the cached tensors occupy; re-capturing a key adds none."""
        with envs.SGLANG_SPLITK_POOL_MAX_MB.override(16):
            small, large = self.capture(SMALL, LARGE)
            (again,) = self.capture(SMALL)
        self.assertIs(again["partial_output"], small["partial_output"])
        self.assertEqual(len(SplitKBufferPool._buffers), 2)
        self.assertEqual(
            SplitKBufferPool._cached_bytes, tensor_bytes(small) + tensor_bytes(large)
        )

    def test_capture_over_limit_raises_and_does_not_cache(self):
        """The buffer that would cross the limit fails, naming its key, the totals and the knob."""
        with envs.SGLANG_SPLITK_POOL_MAX_MB.override(8):
            with self.assertRaises(RuntimeError) as ctx:
                self.capture(SMALL, LARGE)
        message = str(ctx.exception)
        for part in (
            "split_k=4, total_tokens=48",
            "from 3.8 MB in 1 buffers to 9.8 MB",
            "SGLANG_SPLITK_POOL_MAX_MB=8",
            "--cuda-graph-max-bs-decode",
        ):
            self.assertIn(part, message)
        (small,) = SplitKBufferPool._buffers.values()
        self.assertEqual(tuple(small["partial_lse"].shape[:2]), SMALL)
        self.assertEqual(SplitKBufferPool._cached_bytes, tensor_bytes(small))

    def test_clear_resets_the_running_total(self):
        """After clear() a capture is checked against an empty pool, not the stale total."""
        with envs.SGLANG_SPLITK_POOL_MAX_MB.override(8):
            self.capture(SMALL)
            SplitKBufferPool.clear()
            self.assertEqual(SplitKBufferPool._cached_bytes, 0)
            # 3.8 MB + 6.0 MB would cross 8 MB had clear() kept the old total.
            (large,) = self.capture(LARGE)
        self.assertEqual(SplitKBufferPool._cached_bytes, tensor_bytes(large))

    def test_eager_bypasses_pool_and_limit(self):
        """Eager calls get fresh buffers, even for a cached key, and are never counted or capped."""
        with envs.SGLANG_SPLITK_POOL_MAX_MB.override(16):
            (cached,) = self.capture(SMALL)
        with envs.SGLANG_SPLITK_POOL_MAX_MB.override(1):
            first, second = self.eager(LARGE), self.eager(LARGE)
            same_key = self.eager(SMALL)
        self.assertNotEqual(
            first["partial_output"].data_ptr(), second["partial_output"].data_ptr()
        )
        self.assertNotEqual(
            same_key["partial_output"].data_ptr(), cached["partial_output"].data_ptr()
        )
        self.assertEqual(len(SplitKBufferPool._buffers), 1)
        self.assertEqual(SplitKBufferPool._cached_bytes, tensor_bytes(cached))

    def test_non_positive_limit_disables_the_check(self):
        """0 or a negative limit turns the cap off rather than rejecting every capture."""
        for limit_mb in (0, -1):
            with (
                self.subTest(limit_mb=limit_mb),
                envs.SGLANG_SPLITK_POOL_MAX_MB.override(limit_mb),
            ):
                SplitKBufferPool.clear()
                small, large = self.capture(SMALL, LARGE)
                self.assertEqual(
                    SplitKBufferPool._cached_bytes,
                    tensor_bytes(small) + tensor_bytes(large),
                )


if __name__ == "__main__":
    unittest.main()
