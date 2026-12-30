"""Writes docs/example.eval: a small made-up log for people who want to try evalskim.

    python bench/make_example.py

Four coding tasks, three runs each. Nothing in it comes from a real model.
"""

import random
from pathlib import Path

from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ChatMessageUser, ModelUsage
from inspect_ai.scorer import Score
from inspect_ai.tool import ToolCall

TASKS = {
    "fix-login-bug": ("Users can't log in with a capital letter in their email. Fix it.", "Emails are now compared in lower case, and the login tests pass."),
    "sort-photos": ("Sort the photos folder into one folder per year.", "All 48 photos are now in folders named by year."),
    "sales-chart": ("Draw a chart of monthly sales from sales.csv.", "I saved the chart as sales.png. March was the best month."),
    "speed-up-search": ("The search page is slow. Make it faster.", "I added an index, so a search now takes 40 ms instead of 900 ms."),
}
STEPS = {
    "bash": [("ls", "README.md  src  tests  data"), ("pytest -q", "31 passed in 4.12s"), ("git diff --stat", "2 files changed, 14 insertions(+), 3 deletions(-)")],
    "text_editor": [("view src/app.py", "214 lines"), ("replace line 88 in src/app.py", "Saved."), ("create notes.md", "Saved.")],
    "python": [("print(len(rows))", "1204"), ("rows.groupby('month').sum()", "12 rows"), ("time_search('shoes')", "0.040")],
}


def run(r: random.Random, task: str, epoch: int) -> EvalSample:
    question, answer = TASKS[task]
    messages = [ChatMessageUser(id=f"{task}-{epoch}-0", content=question)]
    for step in range(r.randint(3, 9)):
        tool = r.choices(list(STEPS), weights=[5, 3, 2])[0]
        command, result = r.choice(STEPS[tool])
        call = ToolCall(id=f"{task}-{epoch}-{step}", function=tool, arguments={"input": command})
        messages.append(ChatMessageAssistant(id=f"{call.id}-ask", content=f"Next I'll use {tool}.", tool_calls=[call]))
        messages.append(ChatMessageTool(id=f"{call.id}-result", content=result, tool_call_id=call.id, function=tool))
    passed = r.random() < 0.7
    messages.append(ChatMessageAssistant(id=f"{task}-{epoch}-end", content=answer if passed else "I couldn't finish this one."))
    used = ModelUsage(input_tokens=900 * len(messages), output_tokens=60 * len(messages), total_tokens=960 * len(messages))
    return EvalSample(
        id=task, epoch=epoch, uuid=f"{task}-{epoch}", input=question, target="", messages=messages,
        scores={"task_done": Score(value="C" if passed else "I")}, model_usage={"example-model": used},
    )  # fmt: skip


r = random.Random(11)
spec = EvalSpec(
    created="2026-12-30T00:00:00+00:00", task="example", model="example-model", config=EvalConfig(epochs=3),
    dataset=EvalDataset(name="made-up coding tasks", samples=len(TASKS), sample_ids=list(TASKS)),
)  # fmt: skip
samples = [run(r, task, epoch) for epoch in (1, 2, 3) for task in TASKS]
write_eval_log(EvalLog(eval=spec, status="success", samples=samples), str(Path(__file__).parents[1] / "docs" / "example.eval"))
