"""Unit tests for SGLANG_RADIX_LOGPROB_REPREFILL_TOKENS.

When the tree holds back a reused prefix's sliding window (decoder SWA bounded
replay), a request that returns prompt logprobs still reads that window from
its first extend row, so its match stops this many tokens before
logprob_start_len. Every other request keeps the window hold-back only.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from array import array
from types import SimpleNamespace

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.mem_cache.common import match_kv_cache

PROMPT_LEN = 5120
WINDOW = 128


class _StubReq:
    def __init__(self, return_logprob, logprob_start_len):
        self.rid = "req-0"
        self.origin_input_ids = array("q", range(PROMPT_LEN))
        self.output_ids = array("q")
        self.return_logprob = return_logprob
        self.logprob_start_len = logprob_start_len
        self.extra_key = None
        self.cache_salt = None
        self.prefix_len = 0
        self.last_node = None
        self.last_host_node = None
        self.best_match_node = None
        self.host_hit_length = None
        self.num_matched_prefix_tokens = 0
        self.swa_branching_seqlen = None
        self.kv = SimpleNamespace(cache_protected_len=None)

    def _compute_max_prefix_len(self, input_len):
        max_prefix_len = input_len - 1
        if self.return_logprob and self.logprob_start_len >= 0:
            max_prefix_len = min(max_prefix_len, self.logprob_start_len)
        return max(max_prefix_len, 0)


class _FullyCachedTree:
    def __init__(self, reprefill_tail):
        self.reprefill_tail = reprefill_tail

    def swa_reprefill_tail_tokens(self, req=None):
        return self.reprefill_tail

    def match_prefix(self, params):
        return MatchResult(
            device_prefix_len=len(params.key),
            last_device_node=None,
            last_host_node=None,
            best_match_node=None,
            host_hit_length=0,
        )


def _prefix_len(req, reprefill_tail=WINDOW):
    match_kv_cache(
        req,
        _FullyCachedTree(reprefill_tail),
        req.origin_input_ids,
        max_prefix_len=req._compute_max_prefix_len(PROMPT_LEN),
    )
    return req.prefix_len


class TestRadixLogprobReprefill(unittest.TestCase):
    def test_off_keeps_the_match(self):
        with envs.SGLANG_RADIX_LOGPROB_REPREFILL_TOKENS.override(0):
            self.assertEqual(_prefix_len(_StubReq(True, 4096)), 4096)

    def test_prompt_logprob_reader_reprefills(self):
        with envs.SGLANG_RADIX_LOGPROB_REPREFILL_TOKENS.override(256):
            self.assertEqual(_prefix_len(_StubReq(True, 4096)), 4096 - 256)
            self.assertEqual(_prefix_len(_StubReq(True, 100)), 0)
            self.assertEqual(
                _prefix_len(_StubReq(True, PROMPT_LEN - 1)), PROMPT_LEN - 1 - 256
            )

    def test_other_requests_keep_the_window_hold_back(self):
        with envs.SGLANG_RADIX_LOGPROB_REPREFILL_TOKENS.override(256):
            # Generation, output-token logprobs (start = prompt length) and
            # token_ids_logprob (start = -1) read no prompt rows.
            for req in (
                _StubReq(False, -1),
                _StubReq(True, PROMPT_LEN),
                _StubReq(True, -1),
            ):
                self.assertEqual(_prefix_len(req), PROMPT_LEN - WINDOW)

    def test_no_window_hold_back_no_cap(self):
        with envs.SGLANG_RADIX_LOGPROB_REPREFILL_TOKENS.override(256):
            self.assertEqual(_prefix_len(_StubReq(True, 4096), reprefill_tail=0), 4096)


if __name__ == "__main__":
    unittest.main()
