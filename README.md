# evalskim

[![PyPI](https://img.shields.io/pypi/v/evalskim?color=1d3fff)](https://pypi.org/project/evalskim/)
[![Python](https://img.shields.io/pypi/pyversions/evalskim?color=1d3fff)](https://pypi.org/project/evalskim/)
[![CI](https://github.com/Devrajsinh-Jhala/evalskim/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Devrajsinh-Jhala/evalskim/actions/workflows/ci.yml)
[![Mac tests](https://github.com/Devrajsinh-Jhala/evalskim/actions/workflows/mac.yml/badge.svg?branch=main)](https://github.com/Devrajsinh-Jhala/evalskim/actions/workflows/mac.yml)
[![Licence: MIT](https://img.shields.io/pypi/l/evalskim?color=1d3fff)](https://github.com/Devrajsinh-Jhala/evalskim/blob/main/LICENSE)

**Turn huge AI test logs into simple tables.**

When people test an AI agent with [Inspect](https://inspect.aisi.org.uk), everything it says and does is saved in a `.eval`
log. evalskim skims that log and gives you just the parts you ask for, as a table for pandas, Polars or pyarrow.

![Demo: evalskim skims a long log and counts the tools an AI used, then finishes in 0.09 seconds while Inspect's reader takes 8.3](https://devrajsinh-jhala.github.io/evalskim/demo.gif)

[Website](https://devrajsinh-jhala.github.io/evalskim/) ·
[Watch the short video](https://devrajsinh-jhala.github.io/evalskim/#video) ·
[PyPI](https://pypi.org/project/evalskim/) ·
[GitHub](https://github.com/Devrajsinh-Jhala/evalskim)

## Install

```sh
pip install "evalskim[pandas]"
```

Use `evalskim[polars]` for Polars, or plain `evalskim` if you already have the library you want. You need Python 3.10 or
newer. There are ready-made packages for Windows, Linux and macOS. Anywhere else, pip builds it from source, which needs
[Rust](https://rustup.rs) and a C compiler.

## Try it in a minute

You don't need a log of your own. Download the small made-up
[example.eval](https://devrajsinh-jhala.github.io/evalskim/example.eval), then run this next to it:

```python
import evalskim

calls = evalskim.tool_calls("example.eval").to_pandas()
print(calls["function"].value_counts())
```

```text
function
bash           43
text_editor    19
python         15
```

More questions you can ask the same log:

```python
# How many attempts worked? (C is correct, I is incorrect)
evalskim.scores("example.eval").to_pandas()["value"].value_counts()

# Which task used the most tokens?
evalskim.samples("example.eval").to_pandas().groupby("sample_id")["total_tokens"].sum()

# What did the AI say at the end of each attempt?
messages = evalskim.messages("example.eval").to_pandas()
messages[messages["role"] == "assistant"].groupby(["sample_id", "epoch"])["text"].last()
```

## What you can read

| Function | One row per | Columns |
|---|---|---|
| `samples` | sample (one test run) | `uuid`, `input`, `target`, `message_count`, `tool_call_count`, `input_tokens`, `output_tokens`, `total_tokens`, `total_time`, `working_time`, `started_at`, `completed_at`, `error`, `limit`, `metadata` |
| `messages` | message in the final conversation | `message_index`, `message_id`, `role`, `source`, `model`, `text`, `reasoning`, `tool_call_count`, `tool_call_id`, `function`, `error_type`, `error` |
| `tool_calls` | tool call the model made | `message_index`, `call_index`, `tool_call_id`, `function`, `arguments`, `parse_error` |
| `scores` | scorer, per sample | `scorer`, `value`, `value_type`, `value_number`, `answer`, `explanation`, `metadata` |

Every table also starts with `log_file`, `sample_id` and `epoch`.

- **Logs** can be a file, a folder (searched recursively), or a list of either.
- **Results** convert with `to_pandas()`, `to_polars()` or `to_pyarrow()`. They also work directly with anything that accepts Arrow data.
- **`columns`** limits the work as well as the result, so name only what you need: `evalskim.messages("logs/", columns=["role", "text"])`.
- **Structured values** such as `arguments` and `metadata` are JSON text.

Three more functions:

```python
evalskim.read("run.eval")       # all four tables in one pass: .samples, .messages, .tool_calls, .scores
evalskim.header("run.eval")     # the task, model, settings and results, as a dict

# For logs whose text doesn't fit in memory: one piece at a time, never splitting a sample
for piece in evalskim.iter_tables("messages", "logs/", columns=["text"]):
    ...
```

A damaged file raises `evalskim.LogError`, which names the log and the sample.

## For AI agents

If an AI coding agent reads your logs for you, give it our
[skill file](https://github.com/Devrajsinh-Jhala/evalskim/blob/main/skills/evalskim/SKILL.md). A skill is a short note that
an agent reads before it starts a job. This one says when to use evalskim, what each table holds, and when to use Inspect
instead. There is no server to set up.

For Claude Code, install evalskim as above, then run this in your project folder:

```sh
curl --create-dirs -o .claude/skills/evalskim/SKILL.md https://raw.githubusercontent.com/Devrajsinh-Jhala/evalskim/main/skills/evalskim/SKILL.md
```

In Windows PowerShell, type `curl.exe` instead of `curl`. Then ask in plain words, such as "look at my eval results in
logs/. How many runs were correct for each task?"

We gave Claude Sonnet 5 seven questions about Inspect logs, three times each with the skill and three times without:

| | With the skill | Without |
|---|---:|---:|
| Average time per question | 24 s | 44 s |
| Right answers | 21 of 21 | 21 of 21 |
| Tokens per question | 109,000 | 110,000 |

So it saves time, but it didn't make answers more accurate. The time saved went from 45 seconds, on a log with 120 runs, to
under one second, on a question that needs events, which evalskim doesn't read. Times and tokens are the average of the
middle run for each question, and don't count installing evalskim. They leave out four slow runs without the skill, where the
agent searched the whole drive for a file, so two questions have only one timed run without it. We wrote the questions
ourselves, and the 120-run log is made up. Other agents and models may differ.

## Speed

### Six public logs

We checked all four tables against Inspect 0.3.299 on six published evaluation logs from
[Inspect Scout](https://github.com/meridianlabs-ai/inspect_scout/tree/6e5d88bdbc254773df55b40545101d8e07e6c2c8/tests/recorder/logs)
and [METR](https://github.com/METR/inspect-action/tree/564a080fcf47904b6e336c06c8ac0e67a5b710fa/tests).
All 228 samples, 793 messages, 70 tool calls and 228 scores matched under the comparison rules below.

| Question, across all six files | evalskim 0.1.2 | evalskim 0.1.1 | Inspect | Faster than Inspect |
|---|---:|---:|---:|---:|
| calls per tool | 23 ms | 74 ms | 1,421 ms | 62x |
| all four tables | 27 ms | 83 ms | 1,352 ms | 51x |

Medians of 11 warm runs on the laptop below, on battery, with the readers taking turns. The time includes opening the logs,
but not imports, downloads or the correctness check. Inspect loads each file whole, events included, because on logs this
small that is its fastest way. In other sessions 0.1.2 was between 2.2 and 3.7 times faster than 0.1.1. These are small logs,
and all 70 calls come from one file. The gain comes from sharing the work better when a log has several samples, so a single
large sample is no faster than before.

From a checkout with the test dependencies installed, run
[`python bench/public.py`](https://github.com/Devrajsinh-Jhala/evalskim/blob/main/bench/public.py). It downloads the six files
from fixed commits, checks that they are unchanged, compares every row with Inspect and times the readers. Add `--offline` to
use the files it already has.

### Bigger, made-up logs (measured with evalskim 0.1.1)

Median of 3 runs, peak memory of the whole process, against Inspect 0.3.299. "many" is 120 samples of 100 turns (63 MB
unpacked). "long" is one sample of 2,000 turns (293 MB unpacked).

| Log | Question | evalskim | Inspect | Faster |
|---|---|---|---|---|
| many | calls per tool | 0.09 s, 50 MB | 8.3 s, 115 MB | 96x |
| many | all message text | 0.14 s, 74 MB | 8.0 s, 140 MB | 55x |
| many | everything | 0.11 s, 86 MB | 12.2 s, 351 MB | 113x |
| long | calls per tool | 1.4 s, 49 MB | 14.0 s, 274 MB | 10x |
| long | all message text | 1.9 s, 200 MB | 13.2 s, 275 MB | 7x |
| long | everything | 2.0 s, 201 MB | 16.4 s, 893 MB | 8x |

Read these with care:

- The logs in this table are made up, and the text in them is random words. Real logs will differ.
- They were measured on a 4-core laptop (i5-8365U) on battery, with other programs open.
- For "everything", Inspect also loads events, which evalskim doesn't read.
- One sample is read on one thread, so a log with a single huge sample gains less.

**Why it is faster:** Inspect's reader builds a Python object for every message and event. That is right for working with one
sample, but slow for counting things over a folder of logs. evalskim is written in Rust. It streams each sample past a small
buffer, keeps only the columns you asked for, and reads several samples at once.

Run [`python bench/compare.py`](https://github.com/Devrajsinh-Jhala/evalskim/blob/main/bench/compare.py) to measure your own
computer.

## What it doesn't do

- **Events** (model calls, tool events, state changes) are not read. Use Inspect for those.
- **Older `.json` logs** need converting first: `inspect log convert --to eval`.
- **Remote logs** (`s3://` and the like) need downloading first.
- **Chunked samples**, a layout Inspect is still working on, raise an error.
- It never writes logs, and it never sends your data anywhere.

## How it is checked

The tests compare every row and column with Inspect's own reader, on logs written by Inspect 0.3.58, 0.3.150 and 0.3.299 and
on 40 sets of random samples. They also read thousands of damaged files. Two differences are deliberate:

- `started_at` and `completed_at` keep the time zone in the log. Inspect converts them to UTC.
- In logs from before Inspect 0.3.291, text that happens to start with `tc://` stays as written. Inspect changes it to
  `attachment://`.

Both sets run on Windows, Linux (Intel and Arm) and macOS (Apple Silicon and Intel) for every change to the code.

## Develop

You need [Rust](https://rustup.rs) and a C compiler.

```sh
git clone https://github.com/Devrajsinh-Jhala/evalskim
cd evalskim
pip install -e ".[test]"
pytest -n auto
cargo test
```

The [contributing guide](https://github.com/Devrajsinh-Jhala/evalskim/blob/main/CONTRIBUTING.md) has the rest, and the
[changelog](https://github.com/Devrajsinh-Jhala/evalskim/blob/main/CHANGELOG.md) lists what each version added. Found a
problem, or a log it can't read? [Open an issue](https://github.com/Devrajsinh-Jhala/evalskim/issues).

MIT licence. evalskim is an independent project and not part of Inspect AI.
