"""The rows evalskim should return, worked out from Inspect's own reader."""

import json
import math
from datetime import datetime

from inspect_ai.log import read_eval_log


def _reasoning(message):
    if isinstance(message.content, str):
        return None
    parts = [c.reasoning for c in message.content if c.type == "reasoning"]
    return "\n".join(parts) if parts else None


def _plain(value):
    """Inspect objects as the JSON they were read from."""
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value.model_dump(mode="json", exclude_none=True) if hasattr(value, "model_dump") else value


def expected(path):
    rows = {"samples": [], "messages": [], "tool_calls": [], "scores": []}
    for sample in read_eval_log(str(path), resolve_attachments="full").samples or []:
        key = {"log_file": str(path), "sample_id": str(sample.id), "epoch": sample.epoch}
        calls = 0
        for i, message in enumerate(sample.messages):
            tool_calls = getattr(message, "tool_calls", None) or []
            error = getattr(message, "error", None)
            rows["messages"].append(
                key
                | {
                    "message_index": i,
                    "message_id": message.id,
                    "role": message.role,
                    "source": message.source,
                    "model": getattr(message, "model", None),
                    "text": message.text,
                    "reasoning": _reasoning(message),
                    "tool_call_count": len(tool_calls),
                    "tool_call_id": getattr(message, "tool_call_id", None),
                    "function": getattr(message, "function", None),
                    "error_type": error.type if error else None,
                    "error": error.message if error else None,
                }
            )
            for n, call in enumerate(tool_calls):
                rows["tool_calls"].append(
                    key
                    | {
                        "message_index": i,
                        "call_index": n,
                        "tool_call_id": call.id,
                        "function": call.function,
                        "arguments": call.arguments,
                        "parse_error": call.parse_error,
                    }
                )
            calls += len(tool_calls)
        for name, score in (sample.scores or {}).items():
            number = isinstance(score.value, (int, float))
            kinds = {bool: "bool", int: "number", float: "number", str: "str", list: "list", dict: "dict"}
            rows["scores"].append(
                key
                | {
                    "scorer": name,
                    "value": score.value,
                    "value_type": kinds[type(score.value)],
                    "value_number": float(score.value) if number else None,
                    "answer": score.answer,
                    "explanation": score.explanation,
                    "metadata": score.metadata,
                }
            )
        usage = sample.model_usage.values()
        rows["samples"].append(
            key
            | {
                "uuid": sample.uuid,
                "input": _plain(sample.input),
                "target": sample.target,
                "message_count": len(sample.messages),
                "tool_call_count": calls,
                "input_tokens": sum(u.input_tokens for u in usage),
                "output_tokens": sum(u.output_tokens for u in usage),
                "total_tokens": sum(u.total_tokens for u in usage),
                "total_time": sample.total_time,
                "working_time": sample.working_time,
                "started_at": sample.started_at,
                "completed_at": sample.completed_at,
                "error": sample.error.message if sample.error else None,
                "limit": sample.limit.type if sample.limit else None,
                "metadata": sample.metadata,
            }
        )
    return rows


def _drop_nulls(value):
    if isinstance(value, dict):
        return {k: _drop_nulls(v) for k, v in value.items() if v is not None}
    return [_drop_nulls(v) for v in value] if isinstance(value, list) else value


def _same(got, want, column):
    if got is None or want is None:
        return got is want
    if column == "text" and got.startswith("tc://") and want.startswith("attachment://"):
        # Text in an older log that only looks like an old-style reference. Inspect changes its
        # prefix while looking it up and doesn't change it back. evalskim leaves the text alone.
        got = got.replace("tc://", "attachment://", 1)
    if column in ("started_at", "completed_at"):
        # Inspect rewrites these in UTC. evalskim gives the log's own text.
        return datetime.fromisoformat(got) == datetime.fromisoformat(want)
    if isinstance(want, float) and not isinstance(got, str):
        return got == want or (math.isnan(got) and math.isnan(want))
    if not isinstance(want, str) and isinstance(got, str):
        # A structured value: evalskim gives it as JSON text. repr makes NaN equal to NaN.
        got = json.loads(got)
        if column == "input":
            got, want = _drop_nulls(got), _drop_nulls(want)
        return repr(got) == repr(want)
    return got == want and type(got) is type(want)


def compare(got, want, name):
    """`got` is an evalskim.Table, `want` a list of rows from `expected`."""
    got = got.to_pyarrow().to_pylist()
    assert len(got) == len(want), f"{name}: {len(got)} rows, Inspect has {len(want)}"
    for i, (g, w) in enumerate(zip(got, want)):
        assert list(g) == list(w), f"{name}: columns differ"
        for column in w:
            assert _same(g[column], w[column], column), f"{name} row {i} {column}: got {g[column]!r}, Inspect has {w[column]!r}"
