# Contributing

Thanks for helping. Bug reports, questions and small fixes are all welcome.

## Report a problem

[Open an issue](https://github.com/Devrajsinh-Jhala/evalskim/issues/new/choose) with the code you ran and the full error
message. Logs can hold private text, so please don't attach one unless you are sure anyone may read it.

## Change the code

You need Python 3.10 or newer, [Rust](https://rustup.rs) and a C compiler. It helps to work in a virtual environment.

```sh
git clone https://github.com/Devrajsinh-Jhala/evalskim
cd evalskim
pip install -e ".[test]"
```

After changing Rust code, run the `pip install` line again to rebuild it. Before you open a pull request, run what the
automatic checks run:

```sh
cargo fmt --check
cargo clippy --all-targets --features python -- -D warnings
cargo test
pytest -n auto
```

The main rule is that evalskim gives the same answer as Inspect's own reader. If you add a column or fix a wrong value, add
a test that compares the two. For a bigger change, please open an issue first so we can agree on it.

## Where things are

| Folder | What is in it |
|---|---|
| `src/` | the reader, in Rust |
| `python/evalskim/` | the Python functions people call |
| `tests/` | comparisons with Inspect, and damaged files |
| `bench/` | the speed test, and the scripts that make the demo and the example log |
| `docs/` | the website |
