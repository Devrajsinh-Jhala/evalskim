"""Runs small evals with a mock model and leaves their logs in a folder.

    python make_logs.py <folder>

Works with old and new Inspect versions, so the logs in tests/logs can be made with each.
Keep errors out of it: their tracebacks would put local paths into the logs.
"""

import itertools
import sys

from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageUser,
    ContentImage,
    ContentText,
    ModelOutput,
    get_model,
)
from inspect_ai.scorer import Score, mean, scorer
from inspect_ai.solver import generate, solver, use_tools
from inspect_ai.tool import ToolCall, ToolError, tool

try:
    from inspect_ai.model import ContentReasoning
except ImportError:  # older Inspect
    ContentReasoning = None

PIXEL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


@tool
def lookup():
    async def execute(key: str) -> str:
        """Look a key up.

        Args:
            key: The key.
        """
        if key == "missing":
            raise ToolError("no such key: \u201cmissing\u201d")
        return f"value of {key}. " * 40

    return execute


@solver
def odd_messages():
    """Adds every shape of message content the reader has to deal with."""

    async def solve(state, generate):
        state.messages += [
            ChatMessageUser(content=[ContentText(text="look: \U0001f600"), ContentImage(image=PIXEL), ContentText(text="done")]),
            ChatMessageUser(content=[ContentImage(image=PIXEL)]),
            ChatMessageAssistant(
                content=([ContentReasoning(reasoning="first,\nthen")] if ContentReasoning else []) + [ContentText(text="caf\u00e9 \"quoted\" \\ back")],
                tool_calls=[
                    ToolCall(id="a", function="view", arguments={"image": PIXEL, "n": 1, "deep": {"list": [1.5, None, "\t"]}}, type="function"),
                    ToolCall(id="b", function="bad", arguments={}, parse_error="could not parse", type="function"),
                ],
            ),
            ChatMessageAssistant(content=""),
            ChatMessageUser(content="attachment://not-a-real-key"),
            ChatMessageUser(content=[ContentText(text="tc://also-not-one")]),
        ]
        return state

    return solve


@scorer(metrics=[mean()], name="number")
def number():
    async def score(state, target):
        return Score(value=0.25 * state.epoch, answer="x", explanation="because\n" * 30, metadata={"k": [1, 2]})

    return score


@scorer(metrics=[mean()], name="letter")
def letter():
    async def score(state, target):
        return Score(value="C" if state.epoch == 1 else "I")

    return score


@scorer(metrics={"*": [mean()]}, name="parts")
def parts():
    async def score(state, target):
        return Score(value={"a": 1, "b": True})

    return score


def model():
    turn = itertools.cycle(
        [
            ModelOutput.for_tool_call("mockllm/model", "lookup", {"key": "one"}),
            ModelOutput.for_tool_call("mockllm/model", "lookup", {"key": "missing"}),
            ModelOutput.from_content("mockllm/model", "All done. " * 20),
        ]
    )
    return get_model("mockllm/model", custom_outputs=turn)


def main(folder: str) -> None:
    run = dict(log_dir=folder, log_format="eval", max_samples=1, display="none")
    ids = [Sample(id=i, input=f"question {i} " * 20, target=["a", "b"], metadata={"level": i, "note": "\u00fc"}) for i in (10, 9, 101)]
    eval(Task(name="agent", dataset=ids, solver=[use_tools(lookup()), generate()], scorer=[number(), letter()], epochs=2), model=model(), **run)
    named = [Sample(id=i, input=[ChatMessageUser(content="hi"), ChatMessageUser(content="again")], target="") for i in ("10", "9", "org/repo-1", "x_epoch_7")]
    eval(Task(name="odd", dataset=named, solver=odd_messages(), scorer=parts(), message_limit=50), model=model(), **run)


if __name__ == "__main__":
    main(sys.argv[1])
