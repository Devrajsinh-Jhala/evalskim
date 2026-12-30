"""Compare evalskim with Inspect's own reader on made-up logs.

    python bench/compare.py            # writes the logs to bench/logs the first time

Each run is a fresh process, and the two readers take turns so that a change in the computer's
speed affects both. Inspect reads one sample at a time and leaves out the fields the question
doesn't need, except for "everything", which loads the whole log.
"""

import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

LOGS = Path(__file__).parent / "logs"
SHAPES = {"many": (120, 100, 180), "long": (1, 2000, 9000)}  # samples, turns, words per tool result
QUESTIONS = ("calls per tool", "all message text", "everything")
UNUSED = {"events", "events_data", "attachments", "store", "output"}


def conversations(samples: int, turns: int, words: int):
    """Consume each conversation before requesting the next. The demo test uses the same random draws."""
    r = random.Random(7)
    vocabulary = ["".join(r.choices("abcdefghijklmnopqrstuvwxyz_/.", k=r.randint(3, 11))) for _ in range(6000)]

    def text(n: int) -> str:
        return " ".join(r.choices(vocabulary, k=n))

    def steps():
        for _ in range(turns):
            yield r.choice(["bash", "python", "text_editor"]), text(15), text(40), text(words)

    for _ in range(samples):
        yield text(150), steps()


def make(path: Path, samples: int, turns: int, words: int) -> None:
    from inspect_ai.event import ModelEvent
    from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
    from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ChatMessageUser, GenerateConfig, ModelOutput
    from inspect_ai.scorer import Score
    from inspect_ai.tool import ToolCall

    def sample(s, question, steps) -> EvalSample:
        messages = [ChatMessageUser(content=question)]
        events = []
        for t, (tool, command, content, result) in enumerate(steps):
            call = ToolCall(id=f"{s}-{t}", function=tool, arguments={"cmd": command})
            reply = ChatMessageAssistant(content=content, tool_calls=[call])
            output = ModelOutput.from_content("mockllm/model", reply.text)
            events.append(ModelEvent(model="mockllm/model", input=list(messages), tools=[], tool_choice="auto", config=GenerateConfig(), output=output))
            messages += [reply, ChatMessageTool(content=result, tool_call_id=call.id, function=tool)]
        return EvalSample(id=f"s{s}", epoch=1, input="task", target="", messages=messages, events=events, scores={"acc": Score(value=s % 2)})

    dataset = EvalDataset(samples=samples, sample_ids=[f"s{s}" for s in range(samples)])
    spec = EvalSpec(created="2026-12-30T00:00:00+00:00", task="bench", dataset=dataset, model="mockllm/model", config=EvalConfig())
    runs = [sample(s, question, steps) for s, (question, steps) in enumerate(conversations(samples, turns, words))]
    write_eval_log(EvalLog(eval=spec, status="success", samples=runs), str(path))


def peak_megabytes() -> float:
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 1e6
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def ask(reader: str, question: str, path: str) -> None:
    """Answers one question and prints: seconds, peak MB, answer."""
    if reader == "evalskim":
        import pyarrow.compute as pc

        import evalskim
    else:
        from inspect_ai.log import read_eval_log, read_eval_log_samples

    start = time.perf_counter()
    if question == "calls per tool":
        if reader == "evalskim":
            column = evalskim.tool_calls(path, columns=["function"]).to_pyarrow()["function"]
            answer = sorted((d["values"], d["counts"]) for d in column.value_counts().to_pylist())
        else:
            counts: dict[str, int] = {}
            for s in read_eval_log_samples(path, exclude_fields=UNUSED):
                for m in s.messages:
                    for c in getattr(m, "tool_calls", None) or []:
                        counts[c.function] = counts.get(c.function, 0) + 1
            answer = sorted(counts.items())
    elif question == "all message text":
        if reader == "evalskim":
            answer = pc.sum(pc.utf8_length(evalskim.messages(path, columns=["role", "text"]).to_pyarrow()["text"])).as_py()
        else:
            rows = [(m.role, m.text) for s in read_eval_log_samples(path, exclude_fields=UNUSED) for m in s.messages]
            answer = sum(len(text) for _, text in rows)
    elif reader == "evalskim":
        answer = [len(table) for table in evalskim.read(path)]
    else:
        samples = read_eval_log(path).samples
        messages = [m for s in samples for m in s.messages]
        answer = [len(samples), len(messages), sum(len(getattr(m, "tool_calls", None) or []) for m in messages), sum(len(s.scores) for s in samples)]
    seconds = time.perf_counter() - start
    print(f"{seconds:.3f} {peak_megabytes():.0f} {answer}")


def main(runs: int = 3) -> None:
    LOGS.mkdir(exist_ok=True)
    print(f"{'log':6}{'question':18}{'evalskim':>18}{'Inspect':>18}{'faster':>9}")
    for name, shape in SHAPES.items():
        path = LOGS / f"{name}.eval"
        if not path.exists():
            make(path, *shape)
        for question in QUESTIONS:
            results: dict[str, list] = {"evalskim": [], "inspect": []}
            for _ in range(runs):
                for reader, seen in results.items():
                    done = subprocess.run([sys.executable, __file__, reader, question, str(path)], capture_output=True, text=True, check=True)
                    seconds, megabytes, answer = done.stdout.strip().split(" ", 2)
                    seen.append((float(seconds), int(megabytes), answer))
            assert len({r[2] for seen in results.values() for r in seen}) == 1, "the readers disagree"
            medians = {k: statistics.median(r[0] for r in v) for k, v in results.items()}
            cells = [f"{medians[k]:.2f} s, {max(r[1] for r in v)} MB" for k, v in results.items()]
            print(f"{name:6}{question:18}{cells[0]:>18}{cells[1]:>18}{medians['inspect'] / medians['evalskim']:>8.0f}x")


if __name__ == "__main__":
    ask(*sys.argv[1:]) if len(sys.argv) == 4 else main()
