import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import os
import platform
import random
import sys
from pathlib import Path

from .report import build
from .traces import marker


def prompts_for(args, repeat):
    rng = random.Random(args.seed + repeat)
    a = [rng.randrange(40, 400) for _ in range(args.a_in)]
    b = [rng.randrange(40, 400) for _ in range(args.long)]
    return {"A": a, "short": b[:args.short], "long": b}


def conditions(args, budgets):
    for repeat in range(args.repeats):
        order = [(case, budget) for budget in budgets for case in ("alone", "short", "long")]
        random.Random(args.seed + repeat + 30000).shuffle(order)
        for case, budget in order:
            yield repeat, case, budget


def append_trial(file, trial):
    file.write(json.dumps(trial.record(), separators=(",", ":")) + "\n")
    file.flush()


def collect_live(args, file):
    import httpx
    from . import live
    headers = {}
    if key := os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    with (httpx.Client(base_url=args.url.rstrip("/") + "/", headers=headers,
                      timeout=args.timeout, trust_env=False) as client,
          ThreadPoolExecutor(max_workers=1) as pool):
        pool.submit(lambda: None).result()
        for case in ("short", "long"):
            warm = live.run(client, pool, args, case, args.budget, -1, prompts_for(args, -1))
            if warm.error:
                raise RuntimeError(f"{case} warm-up failed: {warm.error}")
        for rep, case, budget in conditions(args, [args.budget]):
            trial = live.run(client, pool, args, case, budget, rep, prompts_for(args, rep))
            append_trial(file, trial)


def collect_cpu(args, file):
    import torch
    from . import reference
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = reference.Decoder(max(args.a_in + args.a_out, args.long + args.b_out)).eval()
    for budget in args.budgets:
        reference.run(model, args, "long", budget, -1, prompts_for(args, -1))
    for rep, case, budget in conditions(args, args.budgets):
        append_trial(file, reference.run(model, args, case, budget, rep, prompts_for(args, rep)))


def main():
    parser = argparse.ArgumentParser(description="Probe streaming latency during long prefills.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("cpu", "live"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--a-in", type=int, default=128)
        p.add_argument("--a-out", type=int, default=64)
        p.add_argument("--short", type=int, default=128)
        p.add_argument("--long", type=int, default=1024 if name == "cpu" else 4096)
        p.add_argument("--b-out", type=int, default=32)
        p.add_argument("--trigger", type=int, default=16)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--repeats", type=int, default=5)
        if name == "cpu":
            p.add_argument("--budgets", type=int, nargs="+", default=[128, 1024])
        else:
            p.add_argument("--model", required=True)
            p.add_argument("--url", default="http://127.0.0.1:8000/v1")
            p.add_argument("--budget", type=int, required=True, help="Label matching server config")
            p.add_argument("--timeout", type=float, default=120)
            p.add_argument("--server-tag", required=True, help="Public hardware, vLLM version and config label")
    sub.add_parser("report").add_argument("folder", type=Path)
    steps = sub.add_parser("steps", help="Show the first eight CPU scheduler decisions after injection")
    steps.add_argument("folder", type=Path)
    steps.add_argument("--case", choices=("alone", "short", "long"), default="long")
    steps.add_argument("--repeat", type=int, default=0)
    steps.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    if args.command == "steps":
        with (args.folder / "trials.jsonl").open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                if (row["case"], row["budget"], row["repeat"]) != (args.case, args.budget, args.repeat):
                    continue
                if not row["steps"]:
                    parser.error("This recording contains client events only.")
                origin = marker(row)
                print("Start from marker (ms)    Step time (ms)    Scheduled work")
                after = (s for s in row["steps"] if s["start_ms"] >= origin)
                from itertools import islice
                for step in islice(after, 8):
                    work = ", ".join(f"{name} {phase} {n}" for name, n, phase in step["work"])
                    print(f"{step['start_ms'] - origin:22.3f} {step['end_ms'] - step['start_ms']:17.3f}    {work}")
                return 0
        parser.error("Could not find that condition and repeat in this recording.")
    elif args.command == "report":
        table = build(args.folder)
    else:
        budgets = args.budgets if args.command == "cpu" else [args.budget]
        if (min(args.a_in, args.short, args.b_out, args.repeats, args.trigger, *budgets) <= 0
                or args.long <= args.short or args.a_out < args.trigger + 8
                or len(set(budgets)) != len(budgets) or getattr(args, "timeout", 1) <= 0):
            parser.error("Use positive lengths, short < long, a_out >= trigger + 8, and distinct budgets.")
        out = args.out
        out.mkdir(parents=True, exist_ok=False)
        meta = {k: v for k, v in vars(args).items() if k not in ("out", "url")}
        meta.update(python=platform.python_version(), system=platform.system(),
                    cpu=platform.processor(), schema=1)
        for pkg in (["torch", "matplotlib"] if args.command == "cpu" else ["httpx", "matplotlib"]):
            meta[pkg] = importlib.metadata.version(pkg)
        if args.command == "cpu":
            meta["torch_threads"] = 1
        (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        with (out / "trials.jsonl").open("w", encoding="utf-8") as file:
            if args.command == "cpu":
                collect_cpu(args, file)
            else:
                collect_live(args, file)
        table = build(out)
    for row in table:
        print(row)
    return int(any(row["valid"] < row["total"] for row in table))


if __name__ == "__main__":
    sys.exit(main())
