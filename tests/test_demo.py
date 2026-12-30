"""The website and GIF should show the counts from the benchmark they describe."""

import runpy
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_demo_matches_many_log():
    bench = runpy.run_path(str(ROOT / "bench/compare.py"))
    conversations = bench["conversations"](*bench["SHAPES"]["many"])
    counts = Counter(tool for _, steps in conversations for tool, *_ in steps)
    site = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    demo = (ROOT / "bench/demo.html").read_text(encoding="utf-8")
    labels = {"bash": "Ran a command", "python": "Ran Python code", "text_editor": "Edited a file"}
    assert set(counts) == set(labels)
    for tool, count in counts.items():
        assert f"<span>{tool}<strong>{count:,}</strong></span>" in site
        assert f"{tool} {count:,} times" in site
        assert f'<small>{labels[tool]}</small><strong data-n="{count}">' in demo
        assert f"{labels[tool].lower()} {count:,} times" in demo.lower()
    assert demo.count('data-n="') == len(counts)
