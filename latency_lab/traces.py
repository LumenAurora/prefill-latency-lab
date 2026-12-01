"""Shared client-clock measurements. Each output event carries its token count."""
from dataclasses import asdict, dataclass, field
from statistics import median


@dataclass
class Stream:
    sent_ms: float = 0.0
    events: list[tuple[float, int]] = field(default_factory=list)
    done_ms: float | None = None
    response_id: str | None = None

    def add(self, at_ms, count):
        previous = self.events[-1][0] if self.events else self.sent_ms
        if at_ms < previous or count <= 0:
            raise ValueError("Output must advance token count on a monotonic clock.")
        self.events.append((at_ms, count))


@dataclass
class Trial:
    case: str
    budget: int
    repeat: int
    trigger: int
    backend: str
    a: Stream = field(default_factory=Stream)
    b: Stream | None = None
    steps: list = field(default_factory=list)
    error: str | None = None

    def record(self):
        return asdict(self)


def marker(row):
    if row["b"] is not None:
        return row["b"]["sent_ms"]
    count = 0
    for at_ms, delta in row["a"]["events"]:
        count += delta
        if count >= row["trigger"]:
            return at_ms
    return None


def gap_series(row):
    """Time (ms) relative to marker, end token index, and observable output gap (ms)."""
    origin = marker(row)
    if origin is None:
        return []
    events = row["a"]["events"]
    values = []
    count = 0
    for i, (at_ms, delta) in enumerate(events):
        count += delta
        if i:
            values.append((at_ms - origin, count, at_ms - events[i - 1][0]))
    return values


def window_result(row, window=8):
    if row["error"]:
        return None
    series = [gap for relative, _, gap in gap_series(row) if relative > 0]
    if len(series) < window:
        return None
    b = row["b"]
    return (max(series[:window]), b["events"][0][0] - b["sent_ms"] if b else None)


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["backend"], row["budget"], row["case"]), []).append(row)
    table = []
    for (backend, budget, case), group in sorted(groups.items()):
        valid = [result for row in group if (result := window_result(row)) is not None]
        ttfts = [ttft for _, ttft in valid if ttft is not None]
        table.append(dict(backend=backend, budget=budget, case=case, total=len(group),
                          valid=len(valid), errors=sum(bool(r["error"]) for r in group),
                          peak_ms=median(x[0] for x in valid) if valid else None,
                          b_ttft_ms=median(ttfts) if ttfts else None))
    return table
