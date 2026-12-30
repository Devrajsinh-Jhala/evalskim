"""Check and time six public Inspect logs. Run from a checkout with the test dependencies.

    python bench/public.py
    python bench/public.py --offline --cache bench/logs/public --runs 11

Only this script downloads logs. evalskim itself never needs the network.
"""

import argparse
import hashlib
import os
import statistics
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import evalskim
from inspect_ai.log import read_eval_log

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from oracle import compare, expected, rewrites_tc_text  # noqa: E402

SCOUT = "https://raw.githubusercontent.com/meridianlabs-ai/inspect_scout/6e5d88bdbc254773df55b40545101d8e07e6c2c8/"
METR = "https://raw.githubusercontent.com/METR/inspect-action/564a080fcf47904b6e336c06c8ac0e67a5b710fa/"
LOGS = [
    (
        SCOUT + "tests/recorder/logs/2025-09-23T08-09-58-04-00_popularity_DN2wbX2ZvACsBpjwptzBRo.eval",
        "8639fb577f07b282da85d1af9983ae9a9a461d17f3500e157286f9f107cb0df4",
    ),
    (
        SCOUT + "tests/recorder/logs/2025-09-23T08-09-58-04-00_security-guide_LuxZJVwvymC3S3SyoJczxB.eval",
        "ce055d4dc4115962d177426a734927645bfebcdf8ff57f6858411d377599a002",
    ),
    (
        SCOUT + "tests/recorder/logs/2025-09-23T08-09-58-04-00_theory-of-mind_bbB4eRCx2rFJLyPH42Cj9r.eval",
        "6b9412fb29c006c9c6b84ffbfaa685e010315fffa33dafbaf4de26a5de6fc87d",
    ),
    (
        SCOUT + "tests/recorder/logs/2025-11-07T10-59-47-05-00_websearch-addition-problem_LqPDntDnkk4h2fSqQ8i6CE.eval",
        "d0887f67e5c484d71a284030be5074adf04fb7cc415affc36b1fe9c303285819",
    ),
    (
        METR + "tests/core/importer/data_fixtures/eval_logs/small.eval",
        "36c47ec0f038602f26fa6147082066c063d45e029952b9f596e5790b5af6736b",
    ),
    (
        METR + "tests/runner/data_fixtures/eval_logs/2025-12-13T23-15-44+00-00_class-eval_XDtHXBaqEHGUBoFoinn2wS.eval",
        "587b901e2b4fbe1fbb14cfa4e8eb7836470b28a3815615134b38206936e4ef31",
    ),
]


def fetch(cache, offline):
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for url, digest in LOGS:
        path = cache / url.rsplit("/", 1)[-1]
        if path.exists() or offline:
            data = path.read_bytes()
        else:
            with urlopen(url, timeout=45) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected contents for {path}")
        if not path.exists():
            path.write_bytes(data)
        paths.append(path)
    return paths


def check(paths):
    totals = Counter()
    functions = Counter()
    for path in paths:
        want = expected(path)
        rewrite = rewrites_tc_text(path)
        for name, table in evalskim.read(path)._asdict().items():
            compare(table, want[name], name, rewrite)
            totals[name] += len(table)
        functions.update(row["function"] for row in want["tool_calls"])
    print("Rows checked against Inspect:", dict(totals))
    print("Tool calls:", dict(functions))
    return functions, totals


# Inspect loads each file whole here. On logs this small that is about three times faster than one sample at a time.
def inspect_counts(paths):
    counts = Counter()
    for path in paths:
        for sample in read_eval_log(str(path)).samples:
            for message in sample.messages:
                counts.update(call.function for call in getattr(message, "tool_calls", None) or [])
    return counts


def inspect_tables(paths):
    totals = Counter()
    for path in paths:
        for sample in read_eval_log(str(path)).samples:
            totals["samples"] += 1
            totals["messages"] += len(sample.messages)
            totals["tool_calls"] += sum(len(getattr(m, "tool_calls", None) or []) for m in sample.messages)
            totals["scores"] += len(sample.scores or {})
    return totals


def skim_counts(paths):
    calls = evalskim.tool_calls(paths, columns=["function"]).to_pyarrow()
    return Counter(calls["function"].to_pylist())


def skim_tables(paths):
    return {name: len(table) for name, table in evalskim.read(paths)._asdict().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(__file__).parent / "logs" / "public")
    parser.add_argument("--offline", action="store_true", help="Use downloaded logs only")
    parser.add_argument("--runs", type=int, default=11)
    args = parser.parse_args()
    if args.runs < 1 or not __debug__:
        parser.error("Use at least one run and enable Python assertions")
    paths = fetch(args.cache, args.offline)
    print(f"Python {sys.version.split()[0]}, Inspect {version('inspect-ai')}, {os.cpu_count()} logical CPUs")
    print(f"evalskim loaded from {evalskim.__file__}")
    functions, totals = check(paths)
    cases = [(skim_counts, functions), (inspect_counts, functions), (skim_tables, totals), (inspect_tables, totals)]
    times = {fn: [] for fn, _ in cases}
    # Warm all readers. Alternate the order and exclude verification and downloads.
    for i in range(args.runs + 1):
        for fn, want in (cases if i % 2 else reversed(cases)):
            start = time.perf_counter_ns()
            result = fn(paths)
            elapsed = time.perf_counter_ns() - start
            if result != want:
                raise ValueError(f"{fn.__name__} disagrees with the reference")
            if i:
                times[fn].append(elapsed / 1e6)
    print(f"Median of {args.runs} warm runs for all six logs (ms)")
    for fn, values in times.items():
        print(f"{fn.__name__:16} {statistics.median(values):9.3f}")


if __name__ == "__main__":
    main()
