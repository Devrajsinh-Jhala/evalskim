"""Every row and column must match what Inspect's own reader gives."""

import random
import string
from pathlib import Path

import pytest

import evalskim

pytest.importorskip("inspect_ai")

from inspect_ai.log import EvalConfig, EvalDataset, EvalError, EvalLog, EvalSample, EvalSpec, write_eval_log  # noqa: E402
from inspect_ai.model import (  # noqa: E402
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentImage,
    ContentReasoning,
    ContentText,
    ModelUsage,
)
from inspect_ai.scorer import Score  # noqa: E402
from inspect_ai.tool import ToolCall, ToolCallError  # noqa: E402
from oracle import compare, expected, rewrites_tc_text  # noqa: E402

LOGS = sorted((Path(__file__).parent / "logs").rglob("*.eval"))
TABLES = evalskim.Tables._fields


@pytest.mark.parametrize("log", LOGS, ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_logs_written_by_inspect(log):
    want, tc = expected(log), rewrites_tc_text(log)
    tables = evalskim.read(log)
    for name in TABLES:
        assert want[name], f"{name}: the log should have some rows"
        compare(getattr(tables, name), want[name], name, tc)
        compare(getattr(evalskim, name)(log), want[name], name, tc)


class Maker:
    """Random samples made of awkward pieces."""

    def __init__(self, seed):
        self.r = random.Random(seed)

    def text(self):
        r = self.r
        kind = r.randrange(9)
        if kind == 0:
            return ""
        if kind == 1:
            return r.choice(["attachment://", "attachment://abc", "tc://x", "tc://", "an attachment://abc inside"])
        if kind == 2:
            return "data:image/png;base64," + "A" * r.randrange(300)
        if kind == 3:
            return "\\" * r.randrange(5) + '"' * r.randrange(5) + "\n\t\r\x00\x1f\x7f"
        if kind == 4:
            return "".join(chr(r.choice([0x41, 0xE9, 0x20AC, 0x1F600, 0x2028, 0xFFFD, 0x10FFFF])) for _ in range(r.randrange(50)))
        if kind == 5:
            return '{"messages": [{"role": "user"}]}' * r.randrange(4)
        return "".join(r.choices(string.printable, k=r.choice([1, 20, 101, 5000])))

    def maybe(self, make):
        return make() if self.r.random() < 0.6 else None

    def json(self, depth=0):
        r = self.r
        kind = r.randrange(8 if depth < 3 else 6)
        if kind < 2:
            return self.text()
        if kind < 6:
            return r.choice([None, True, False, 0, -1, 2**53 + 1, 1.5, -1e-300, 1e22, 10**25])
        if kind == 6:
            return [self.json(depth + 1) for _ in range(r.randrange(4))]
        return self.dict(depth + 1)

    def dict(self, depth=0):
        return {self.text()[:40] + str(i): self.json(depth) for i in range(self.r.randrange(4))}

    def content(self):
        if self.r.random() < 0.5:
            return self.text()
        parts = [
            lambda: ContentText(text=self.text()),
            lambda: ContentReasoning(reasoning=self.text()),
            lambda: ContentImage(image="data:image/png;base64," + "B" * self.r.randrange(200)),
        ]
        return [self.r.choice(parts)() for _ in range(self.r.randrange(5))]

    def message(self):
        kind = self.r.randrange(4)
        source = self.r.choice([None, "input", "generate"])
        if kind == 0:
            return ChatMessageSystem(content=self.content(), source=source)
        if kind == 1:
            return ChatMessageUser(content=self.content(), source=source, metadata=self.maybe(self.dict))
        if kind == 2:
            error = self.maybe(lambda: ToolCallError(self.r.choice(["timeout", "unknown", "parsing"]), self.text()))
            return ChatMessageTool(content=self.content(), tool_call_id=self.maybe(self.text), function=self.maybe(self.text), error=error)
        calls = [
            ToolCall(id=self.text(), function=self.text(), arguments=self.dict(), parse_error=self.maybe(self.text))
            for _ in range(self.r.randrange(4))
        ]
        return ChatMessageAssistant(content=self.content(), tool_calls=self.r.choice([calls, calls or None]), model=self.maybe(self.text))

    def score(self):
        value = self.r.choice(["C", "", "1", 1, 0, 0.1, True, False, float("nan"), float("inf"), float("-inf"), [1, "a", True], {"a": 1.5, "b": None}])
        return Score(value=value, answer=self.maybe(self.text), explanation=self.maybe(self.text), metadata=self.maybe(self.dict))

    def usage(self):
        n = self.r.randrange(10**9)
        return ModelUsage(input_tokens=n, output_tokens=n // 3, total_tokens=n + n // 3)

    def sample(self, id, epoch):
        r = self.r
        return EvalSample(
            id=id,
            epoch=epoch,
            input=self.text() if r.random() < 0.7 else [self.message() for _ in range(r.randrange(3))],
            target=r.choice([self.text(), [self.text(), self.text()], []]),
            messages=[self.message() for _ in range(r.randrange(8))],
            scores=self.maybe(lambda: {self.text() + str(i): self.score() for i in range(r.randrange(4))}),
            metadata=self.dict(),
            store=self.dict(),
            model_usage={f"m{i}": self.usage() for i in range(r.randrange(3))},
            total_time=self.maybe(r.random),
            working_time=self.maybe(r.random),
            started_at=self.maybe(lambda: "2026-12-30T10:00:00+05:30"),
            error=self.maybe(lambda: EvalError(message=self.text(), traceback="", traceback_ansi="")),
            uuid=self.maybe(lambda: f"u{r.random()}"),
        )


@pytest.mark.parametrize("seed", range(40))
def test_random_samples(seed, tmp_path):
    maker = Maker(seed)
    ids = [3, 20, 100, 1] if seed % 2 else ["3", "20", "a b", "org/x_epoch_2", "\u00e9"]
    samples = [maker.sample(id, epoch) for epoch in (1, 2, 10) for id in ids]
    spec = EvalSpec(created="2026-12-30T00:00:00+00:00", task="t", dataset=EvalDataset(), model="m", config=EvalConfig())
    path = tmp_path / "random.eval"
    write_eval_log(EvalLog(eval=spec, status="success", samples=samples), str(path))
    want, tc = expected(path), rewrites_tc_text(path)
    tables = evalskim.read(path)
    for name in TABLES:
        compare(getattr(tables, name), want[name], name, tc)
