# Changelog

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
