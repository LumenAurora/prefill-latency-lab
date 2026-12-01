import unittest
from types import SimpleNamespace

import torch

from latency_lab.reference import Decoder, plan, run


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.model = Decoder(40).eval()

    @torch.inference_mode()
    def test_cached_chunks_match_full_prefix_logits(self):
        ids = torch.tensor([4, 8, 9, 15, 16, 1, 4, 3])
        shape = (4, 40, 32)
        def cache():
            return (torch.empty(shape), torch.empty(shape))
        kv = cache()
        start = 0
        for stop in (2, 5, 6, 8):
            actual = self.model(ids[start:stop], kv, start)
            expected = self.model(ids[:stop], cache(), 0)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
            start = stop

    def test_decode_before_prefill_and_exact_budget(self):
        prefill = SimpleNamespace(decoding=False, prompt=list(range(20)), cursor=3)
        decode = SimpleNamespace(decoding=True)
        work = plan({"B": prefill, "A": decode}, 4)
        self.assertEqual(work, [("A", 1, "decode"), ("B", 3, "prefill")])

    def test_evidence_matches_executed_work(self):
        args = SimpleNamespace(trigger=3, a_out=12, b_out=2)
        trial = run(self.model, args, "long", 4, 0, {"A": [40]*5, "long": [41]*13})
        self.assertEqual(len(trial.a.events), 12)
        self.assertEqual(len(trial.b.events), 2)
        self.assertGreaterEqual(trial.b.sent_ms, trial.a.events[2][0])
        self.assertLess(trial.b.sent_ms, trial.a.events[3][0])
        mixed = [s for s in trial.steps if len(s["work"]) == 2]
        self.assertTrue(mixed)
        self.assertTrue(all(sum(n for _, n, _ in s["work"]) <= 4 for s in trial.steps))
        self.assertEqual(sum(n for s in trial.steps for name, n, kind in s["work"]
                             if name == "B" and kind == "prefill"), 13)
