import unittest
from latency_lab.traces import Stream, Trial, gap_series, marker, summarize, window_result


def fixture():
    row = Trial("long", 128, 0, 3, "fixture", b=Stream(sent_ms=5)).record()
    row["a"]["events"] = [(1, 1), (3, 3), (7, 1), (17, 1), (18, 1), (19, 1),
                          (20, 1), (21, 1), (22, 1), (23, 1), (100, 1)]
    row["b"]["events"] = [(11, 2)]
    return row


class TraceTests(unittest.TestCase):
    def test_straddling_gap_and_fixed_window(self):
        row = fixture()
        self.assertEqual(marker(row), 5)
        self.assertEqual(gap_series(row)[1], (2, 5, 4))
        self.assertEqual(window_result(row), (10, 6))

    def test_failure_and_insufficient_followup_count_in_denominator(self):
        rows = [fixture() for _ in range(3)]
        rows[1]["error"] = "timeout"
        rows[2]["b"]["sent_ms"] = 99
        item, = summarize(rows)
        self.assertEqual((item["valid"], item["total"], item["errors"]), (1, 3, 1))

    def test_trigger_counts_tokens_not_events(self):
        row = fixture()
        row["b"] = None
        self.assertEqual(marker(row), 3)

    def test_reject_out_of_order(self):
        trace = Stream(sent_ms=10)
        with self.assertRaises(ValueError):
            trace.add(9, 2)
