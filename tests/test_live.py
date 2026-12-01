from concurrent.futures import ThreadPoolExecutor
from threading import Event
import json
import unittest
from types import SimpleNamespace

import httpx

from latency_lab.live import run, sse_data
from latency_lab.traces import window_result


class Wire(httpx.SyncByteStream):
    def __init__(self, byte_chunks):
        self.chunks = byte_chunks

    def __iter__(self):
        for chunk in self.chunks:
            yield chunk


def packet(tokens):
    return "data: " + json.dumps({"id": "cmpl-fixture", "choices": [{"token_ids": tokens}]}) + "\n\n"


class LiveTests(unittest.TestCase):
    def exercise(self, handler, case="long"):
        args = SimpleNamespace(model="fixture", trigger=3, a_out=17, b_out=2, timeout=2)
        transport = httpx.MockTransport(handler)
        with (httpx.Client(transport=transport, base_url="http://test/v1/") as client,
              ThreadPoolExecutor(max_workers=1) as pool):
            return run(client, pool, args, case, 128, 0, {"A": [42], "long": [50, 50]})

    def test_split_transport_chunks_and_overlapping_requests(self):
        seen = []
        b_started = Event()
        def handler(request):
            payload = json.loads(request.content)
            seen.append(payload)
            n = payload["max_tokens"]
            if n == 2:
                b_started.set()
            sizes = [3] + [1]*(n-3) if n > 3 else [n]
            frames = [packet([40]*size) for size in sizes]
            frames.append("data: [DONE]\n\n")
            chunks = [piece.encode() for frame in frames for piece in (frame[:7], frame[7:])]
            def paced():
                for i, chunk in enumerate(chunks):
                    if n > 3 and i == 2:
                        self.assertTrue(b_started.wait(timeout=2))
                    yield chunk
            return httpx.Response(200, stream=Wire(paced()))
        trial = self.exercise(handler)
        self.assertIsNone(trial.error)
        self.assertEqual([len(p["prompt"]) for p in seen], [1, 2])
        self.assertEqual(trial.a.events[0][1], 3)
        self.assertEqual(trial.a.response_id, "cmpl-fixture")
        self.assertGreaterEqual(trial.b.sent_ms, trial.a.events[0][0])
        self.assertLess(trial.b.sent_ms, trial.a.events[-1][0])
        self.assertIsNotNone(window_result(trial.record()))

    def test_truncated_stream_is_recorded_as_failure(self):
        trial = self.exercise(lambda _: httpx.Response(200, text=packet([41])), "alone")
        self.assertIn("before [DONE]", trial.error)

    def test_absent_token_ids_explained(self):
        trial = self.exercise(lambda _: httpx.Response(
            200, text='data: {"choices":[{"text":"word"}]}\n\ndata: [DONE]\n\n'), "alone")
        self.assertIn("Missing token_ids", trial.error)

    def test_premature_done(self):
        trial = self.exercise(lambda _: httpx.Response(
            200, text=packet([43]) + "data: [DONE]\n\n"), "alone")
        self.assertIn("Expected 17", trial.error)

    def test_multiline_sse_and_heartbeat(self):
        def lines():
            for line in [": ping", "", "data: first", "data: second", ""]:
                yield line
        self.assertEqual(list(sse_data(lines())), ["first\nsecond"])
