# evalskim

[![CI](https://github.com/Devrajsinh-Jhala/evalskim/actions/workflows/ci.yml/badge.svg)](https://github.com/Devrajsinh-Jhala/evalskim/actions/workflows/ci.yml)

Reads [Inspect AI](https://inspect.aisi.org.uk) `.eval` logs as tables, quickly and with little memory.

**New to this?** [The website](https://devrajsinh-jhala.github.io/evalskim/) explains it from the start and has an example log to try.

![Demo: evalskim skims a long log and counts the tools an AI used, then finishes in 0.09 seconds while Inspect's reader takes 8.3](https://devrajsinh-jhala.github.io/evalskim/demo.gif)

Inspect's reader builds a Python object for every message and event. That is right for working with one sample, but slow
when you only want to count tool calls over a folder of logs. evalskim streams each sample past a small buffer, keeps the
columns you asked for, and reads several samples at once. It is written in Rust and doesn't need Inspect installed.

```sh
pip install evalskim            # add [pandas] or [polars] for to_pandas() or to_polars()
```

There are ready-made packages for Windows, Linux and macOS (Intel Macs from version 0.1.1). Anywhere else, pip builds it from
source, which needs [Rust](https://rustup.rs) and a C compiler.

```python
import evalskim

calls = evalskim.tool_calls("logs/", columns=["sample_id", "function"])
calls.to_pandas()["function"].value_counts()
```

## Tables

| Function | One row per | Columns |
|---|---|---|
| `samples` | sample | `uuid`, `input`, `target`, `message_count`, `tool_call_count`, `input_tokens`, `output_tokens`, `total_tokens`, `total_time`, `working_time`, `started_at`, `completed_at`, `error`, `limit`, `metadata` |
| `messages` | message in the final conversation | `message_index`, `message_id`, `role`, `source`, `model`, `text`, `reasoning`, `tool_call_count`, `tool_call_id`, `function`, `error_type`, `error` |
| `tool_calls` | tool call the model made | `message_index`, `call_index`, `tool_call_id`, `function`, `arguments`, `parse_error` |
| `scores` | scorer, per sample | `scorer`, `value`, `value_type`, `value_number`, `answer`, `explanation`, `metadata` |

Every table also starts with `log_file`, `sample_id` and `epoch`.

- **Logs** can be a file, a folder (searched recursively), or a list of either.
- **Results** convert with `to_pandas()`, `to_polars()` or `to_pyarrow()`. They also work directly with anything that accepts Arrow data.
- **`columns`** limits the work as well as the result, so name only what you need.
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

## Speed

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

- The logs are made up, and the text in them is random words. Real logs will differ.
- They were measured on a 4-core laptop (i5-8365U) on battery, with other programs open.
- For "everything", Inspect also loads events, which evalskim doesn't read.
- One sample is read on one thread, so a log with a single huge sample gains less.

Run `python bench/compare.py` to measure your own computer.

## What it doesn't do

- **Events** (model calls, tool events, state changes) are not read. Use Inspect for those.
- **Older `.json` logs** need converting first: `inspect log convert --to eval`.
- **Remote logs** (`s3://` and the like) need downloading first.
- **Chunked samples**, a layout Inspect is still working on, raise an error.
- It never writes logs.

## How it is checked

The tests compare every row and column with Inspect's own reader, on logs written by Inspect 0.3.58, 0.3.150 and 0.3.299 and
on 40 sets of random samples. They also read thousands of damaged files. Two differences are deliberate:

- `started_at` and `completed_at` keep the time zone in the log. Inspect converts them to UTC.
- In logs from before Inspect 0.3.291, text that happens to start with `tc://` stays as written. Inspect changes it to
  `attachment://`.

Both sets run on Windows, Linux and macOS for every change.

## Develop

You need [Rust](https://rustup.rs) and a C compiler.

```sh
pip install -e ".[test]"
pytest -n auto
cargo test
```

MIT licence. evalskim is an independent project and not part of Inspect AI.
