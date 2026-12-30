# Changelog

## 0.1.2 (2026-12-31)

- Logs with several samples are read faster, because the work is split into smaller parts that every processor core can
  share. On six public logs it is about three times faster than 0.1.1. A single huge sample takes the same time as before.
- Ctrl+C now works even while many small parts are finishing one after another.
- New benchmark, `bench/public.py`, which checks and times evalskim on six public logs from Inspect Scout and METR.
- The website, GIF and video showed tool counts from an early draft of the test log. They now match the log that
  `bench/compare.py` makes, and a test keeps them that way.

## 0.1.1 (2026-12-30)

- Ready-made package for Intel Macs, so they no longer need Rust to install evalskim.
- New README, with an example log anyone can try.
- The package page now lists the Python versions that work: 3.10 to 3.14.

The code that reads logs is the same as in 0.1.0.

## 0.1.0 (2026-12-30)

First release.

- `samples`, `messages`, `tool_calls` and `scores` read Inspect AI `.eval` logs as tables for pandas, Polars or pyarrow.
- `read` gives all four tables in one pass, `iter_tables` reads logs too big for memory, and `header` gives the task,
  model, settings and results.
- Ready-made packages for Windows, Linux (Intel and Arm) and Apple Silicon Macs.
