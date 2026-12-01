"""Single-thread CPU reference with real causal attention and a KV cache per request."""
import time

import torch
from torch import nn
from torch.nn import functional as F

from .traces import Stream, Trial


class Decoder(nn.Module):
    width = 128
    heads = 4
    vocab = 512

    def __init__(self, capacity):
        super().__init__()
        self.embedding = nn.Embedding(self.vocab, self.width)
        self.position = nn.Embedding(capacity, self.width)
        self.norm = nn.LayerNorm(self.width)
        self.qkv = nn.Linear(self.width, 3 * self.width, bias=False)
        self.projection = nn.Linear(self.width, self.width, bias=False)
        self.mlp = nn.Sequential(nn.LayerNorm(self.width), nn.Linear(self.width, 256),
                                 nn.GELU(), nn.Linear(256, self.width))
        self.readout = nn.Linear(self.width, self.vocab, bias=False)

    def forward(self, ids, cache, start):
        stop = start + len(ids)
        positions = torch.arange(start, stop)
        x = self.embedding(ids) + self.position(positions)
        q, k, v = self.qkv(self.norm(x)).view(len(ids), 3, self.heads, -1).unbind(1)
        keys, values = cache
        keys[:, start:stop].copy_(k.transpose(0, 1))
        values[:, start:stop].copy_(v.transpose(0, 1))
        # Queries in later chunks start at an absolute position inside the cache.
        mask = None
        if start and len(ids) > 1:
            mask = torch.arange(stop)[None, :] <= positions[:, None]
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1), keys[:, :stop], values[:, :stop],
            attn_mask=mask, is_causal=(start == 0 and len(ids) > 1))
        x = x + self.projection(attn.transpose(0, 1).reshape(len(ids), self.width))
        return self.readout((x + self.mlp(x))[-1])


class Request:
    def __init__(self, network, ids, output_len, stream):
        self.prompt = torch.tensor(ids)
        self.limit = output_len
        self.stream = stream
        shape = (network.heads, len(ids) + output_len, network.width // network.heads)
        self.cache = (torch.empty(shape), torch.empty(shape))
        self.cursor = 0
        self.generated = 0
        self.next_id = None

    @property
    def decoding(self):
        return self.cursor >= len(self.prompt)

    def advance(self, model, n):
        ids = self.next_id if self.decoding else self.prompt[self.cursor:self.cursor + n]
        logits = model(ids, self.cache, self.cursor)
        self.cursor += n
        if self.decoding:
            self.next_id = logits.argmax().reshape(1)
            self.generated += 1
            return True
        return False


def plan(active, budget):
    """Batch barrier after the selected work. Decode first, then FCFS prompt chunks."""
    work = []
    for name, req in sorted(active.items(), key=lambda entry: not entry[1].decoding):
        if budget == 0:
            break
        n = 1 if req.decoding else min(budget, len(req.prompt) - req.cursor)
        work.append((name, n, "decode" if req.decoding else "prefill"))
        budget -= n
    return work


@torch.inference_mode()
def run(model, args, case, budget, repeat, prompts):
    trial = Trial(case, budget, repeat, args.trigger, "cpu-reference")
    a = Request(model, prompts["A"], args.a_out, trial.a)
    b = None
    if case != "alone":
        trial.b = Stream()
        b = Request(model, prompts[case], args.b_out, trial.b)
    active = {"A": a}
    origin = time.perf_counter_ns()
    now = lambda: (time.perf_counter_ns() - origin) / 1e6
    while active:
        start = now()
        work = plan(active, budget)
        emitted = [name for name, n, _ in work if active[name].advance(model, n)]
        end = now()
        trial.steps.append(dict(start_ms=start, end_ms=end, work=work))
        for name in emitted:
            req = active[name]
            req.stream.add(end, 1)
            if req.generated == req.limit:
                req.stream.done_ms = end
                del active[name]
        if b is not None and a.generated == args.trigger:
            trial.b.sent_ms = now()
            active["B"] = b
            b = None
    return trial
