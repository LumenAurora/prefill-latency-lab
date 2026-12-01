#!/usr/bin/env python3
#SBATCH --job-name=prefill-latency
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:50:00
"""Run both token budgets on one allocated GPU, using an offline model snapshot."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


def commands(model, alias, port, budget, repeats, tag, out):
    server = ["vllm", "serve", str(model), "--served-model-name", alias,
              "--host", "127.0.0.1", "--port", str(port), "--max-model-len", "8192",
              "--max-num-seqs", "16", "--max-num-batched-tokens", str(budget),
              "--enable-chunked-prefill", "--no-enable-prefix-caching"]
    probe = [sys.executable, "-m", "latency_lab", "live", "--url", f"http://127.0.0.1:{port}/v1",
             "--model", alias, "--server-tag", tag, "--budget", str(budget),
             "--repeats", str(repeats), "--out", str(out / f"budget-{budget}")]
    return server, probe


def wait_for_model(server, port, alias, headers):
    import httpx
    deadline = time.monotonic() + 600
    with httpx.Client(trust_env=False, timeout=2, headers=headers) as client:
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited with code {server.returncode}. See the server log.")
            try:
                r = client.get(f"http://127.0.0.1:{port}/v1/models")
                if r.status_code == 200 and any(m["id"] == alias for m in r.json()["data"]):
                    return
                if r.status_code in (401, 403):
                    raise RuntimeError(f"Model endpoint denied access ({r.status_code}).")
            except httpx.TransportError:
                pass
            time.sleep(2)
    raise TimeoutError("vLLM did not expose the expected model within 600 seconds.")


def stop_server(server):
    # Only signal the process group created by this job.
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        server.wait()
        return
    try:
        server.wait(timeout=40)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="Local Hugging Face snapshot directory")
    p.add_argument("--revision", required=True, help="Revision of the local model weights")
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--budgets", type=int, nargs=2, default=[512, 2048])
    p.add_argument("--plan", action="store_true", help="Print commands without allocating a GPU")
    args = p.parse_args()
    if args.repeats < 1 or len(set(args.budgets)) != 2 or min(args.budgets) < 16:
        p.error("Use positive repeats and two different budgets of at least 16.")
    if args.plan:
        for budget in args.budgets:
            for cmd in commands(args.model, "prefill-preview", 8000, budget, args.repeats,
                                "preview", Path("runs/slurm-preview")):
                print(subprocess.list2cmdline(cmd))
        return
    job = os.environ.get("SLURM_JOB_ID")
    if not job or "headnode" in socket.gethostname().lower():
        p.error("Submit this program with sbatch from the repository root.")
    model = args.model.resolve(strict=True)
    if not (model / "config.json").is_file():
        p.error("The model directory must contain a complete local snapshot with config.json.")

    import torch
    if torch.cuda.device_count() != 1:
        p.error("The job must see exactly one allocated GPU.")
    gpu = torch.cuda.get_device_name(0)
    vllm = importlib.metadata.version("vllm")
    tag = f"{gpu}_vllm-{vllm}"
    out = Path("runs") / f"slurm-{job}"
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(model_revision=args.revision, gpu=gpu, vllm=vllm, torch=torch.__version__,
                cuda=torch.version.cuda, budgets=args.budgets, repeats=args.repeats)
    (out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
    headers = {"Authorization": "Bearer " + env["VLLM_API_KEY"]} if env.get("VLLM_API_KEY") else {}
    for budget in args.budgets:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        alias = f"prefill-{job}-{budget}"
        server_cmd, probe = commands(model, alias, port, budget, args.repeats, tag, out)
        with (out / f"server-{budget}.log").open("w") as log:
            server = subprocess.Popen(server_cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
            try:
                wait_for_model(server, port, alias, headers)
                subprocess.run(probe, env=env, check=True)
            finally:
                stop_server(server)


if __name__ == "__main__":
    main()
