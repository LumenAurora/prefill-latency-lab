"""Paired streaming probes for a vLLM /v1/completions server."""
import json
import time

import httpx

from .traces import Stream, Trial


def sse_data(lines):
    fields = []
    for line in lines:
        if not line:
            if fields:
                yield "\n".join(fields)
                fields.clear()
        elif line.startswith("data:"):
            fields.append(line[5:].removeprefix(" "))
    if fields:
        yield "\n".join(fields)


def stream_request(client, model, ids, limit, trace, now, deadline, on_output=None):
    payload = dict(model=model, prompt=ids, max_tokens=limit, ignore_eos=True,
                   temperature=0, stream=True, return_token_ids=True)
    trace.sent_ms = now()
    count = 0
    with client.stream("POST", "completions", json=payload) as response:
        response.raise_for_status()
        for raw in sse_data(response.iter_lines()):
            if time.monotonic() > deadline:
                raise TimeoutError("Trial exceeded the configured time limit.")
            if raw == "[DONE]":
                if count != limit:
                    raise ValueError(f"Expected {limit} generated token IDs, received {count}.")
                trace.done_ms = now()
                return
            packet = json.loads(raw)
            if "error" in packet:
                raise ValueError(f"Server stream error: {packet['error'].get('type', 'unknown')}")
            for choice in packet.get("choices", []):
                tokens = choice.get("token_ids")
                if tokens is None and choice.get("text"):
                    raise ValueError("Missing token_ids; enable vLLM return_token_ids support.")
                if tokens:
                    trace.add(now(), len(tokens))
                    trace.response_id = packet.get("id", trace.response_id)
                    count += len(tokens)
                    if on_output:
                        on_output(count)
    raise ValueError("Stream ended before [DONE].")


def run(client, pool, args, case, budget, repeat, prompts):
    trial = Trial(case, budget, repeat, args.trigger, "vllm-http")
    origin = time.perf_counter_ns()
    now = lambda: (time.perf_counter_ns() - origin) / 1e6
    pending_b = None

    deadline = time.monotonic() + args.timeout

    def trigger(count):
        nonlocal pending_b
        if case != "alone" and pending_b is None and count >= args.trigger:
            trial.b = Stream()
            pending_b = pool.submit(stream_request, client, args.model, prompts[case],
                                    args.b_out, trial.b, now, deadline)

    failures = (TimeoutError, httpx.HTTPError, ValueError, KeyError)
    try:
        stream_request(client, args.model, prompts["A"], args.a_out,
                       trial.a, now, deadline, trigger)
    except failures as exc:
        trial.error = f"A / {type(exc).__name__}: {exc}"
    if pending_b is not None:
        try:
            pending_b.result()
        except failures as exc:
            issue = f"B / {type(exc).__name__}: {exc}"
            trial.error = f"{trial.error}; {issue}" if trial.error else issue
    return trial
