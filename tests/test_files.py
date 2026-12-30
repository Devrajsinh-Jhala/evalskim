"""Damaged, unusual and unfinished files. None of this needs Inspect."""

import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import evalskim

LOGS = sorted((Path(__file__).parent / "logs").rglob("*.eval"))


def sample(id="a", epoch=1, **fields):
    return {"id": id, "epoch": epoch, "input": "q", "target": "t", "messages": [], "scores": {}} | fields


def write(path, samples, names=None, method=zipfile.ZIP_DEFLATED, header=True):
    with zipfile.ZipFile(path, "w", method) as z:
        if header:
            z.writestr("header.json", json.dumps({"version": 2, "status": "success"}))
        for i, s in enumerate(samples):
            name = names[i] if names else f"samples/{s['id']}_epoch_{s['epoch']}.json"
            z.writestr(name, s if isinstance(s, (str, bytes)) else json.dumps(s))
    return path


def rows(table):
    return table.to_pyarrow().to_pylist()


def ids(path):
    return [(r["sample_id"], r["epoch"]) for r in rows(evalskim.samples(path))]


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_other_compression(tmp_path, method):
    log = write(tmp_path / "a.eval", [sample(messages=[{"role": "user", "content": "x" * 300_000}])], method=method)
    assert rows(evalskim.messages(log, ["text"])) == [{"text": "x" * 300_000}]


def test_a_sample_run_again_replaces_the_first(tmp_path):
    with pytest.warns(UserWarning, match="Duplicate name"):
        log = write(tmp_path / "a.eval", [sample(target="old"), sample(id="b"), sample(target="new")])
    assert [(r["sample_id"], r["target"]) for r in rows(evalskim.samples(log))] == [("a", "new"), ("b", "t")]


def test_order_follows_inspect(tmp_path):
    numbers = write(tmp_path / "n.eval", [sample(i, e) for e in (2, 10, 1) for i in (10, 9)])
    assert ids(numbers) == [(i, e) for e in (1, 2, 10) for i in ("9", "10")]
    text = write(tmp_path / "t.eval", [sample(i) for i in ("9", "10")])
    assert ids(text) == [("10", 1), ("9", 1)]


def test_attachments_are_filled_in(tmp_path):
    messages = [
        {"role": "user", "content": "attachment://k1"},
        {"content": [{"text": "attachment://k2", "type": "text"}, {"type": "text", "text": "tc://k1"}], "role": "assistant",
         "tool_calls": [{"id": "1", "function": "f", "arguments": {"attachment://k1": ["attachment://k2", "say \"attachment://k1\"", "attachment://none"]}}]},
    ]
    attachments = {"k1": "one", "k2": 'two "quoted"\n\u00e9\x01', "k3": "unused"}
    late = sample(messages=messages, attachments=attachments)
    early = {"attachments": attachments} | late
    for i, s in enumerate((late, early)):
        # The samples around it must be left alone when it is read twice.
        log = write(tmp_path / f"{i}.eval", [sample(id="0", messages=messages[:0] + [{"role": "user", "content": "hi"}]), s, sample(id="z")])
        tables = evalskim.read(log)
        assert [r["text"] for r in rows(tables.messages)] == ["hi", "one", 'two "quoted"\n\u00e9\x01\none']
        (call,) = rows(tables.tool_calls)
        assert json.loads(call["arguments"]) == {"attachment://k1": [attachments["k2"], 'say "attachment://k1"', "attachment://none"]}
        assert [r["sample_id"] for r in rows(tables.messages)] == ["0", "a", "a"]
        assert [r["message_count"] for r in rows(tables.samples)] == [1, 2, 0]


def test_old_field_names(tmp_path):
    old = sample(messages=[{"role": "tool", "content": "attachment://k", "tool_error": "boom"}], transcript={"events": [], "content": {"k": "v"}})
    del old["scores"]
    old["score"] = {"value": 1}
    tables = evalskim.read(write(tmp_path / "a.eval", [old]))
    (message,) = rows(tables.messages)
    assert (message["text"], message["error_type"], message["error"]) == ("v", "unknown", "boom")
    (score,) = rows(tables.scores)
    assert (score["scorer"], score["value_number"]) == (None, 1.0)


def test_unfinished_log(tmp_path):
    log = tmp_path / "a.eval"
    with zipfile.ZipFile(log, "w") as z:
        z.writestr("_journal/start.json", '{"version": 2, "eval": {"task": "t"}}')
        z.writestr("samples/a_epoch_1.json", json.dumps(sample()))
    assert evalskim.header(log)["eval"] == {"task": "t"}
    assert ids(log) == [("a", 1)]


def test_a_log_without_samples(tmp_path):
    log = write(tmp_path / "a.eval", [])
    for table in evalskim.read(log):
        assert len(table) == 0
        assert table.to_pyarrow().column_names == table.column_names
        assert list(table.to_pandas().columns) == list(table.to_polars().columns) == table.column_names
    assert list(evalskim.iter_tables("messages", log)) == []
    assert len(evalskim.samples([])) == 0


def test_more_members_than_a_plain_zip_can_hold(tmp_path):
    log = write(tmp_path / "a.eval", [json.dumps(sample(i))for i in range(66_000)], names=[f"samples/{i}_epoch_1.json" for i in range(66_000)], method=zipfile.ZIP_STORED)
    got = evalskim.samples(log, ["sample_id"]).to_pyarrow()["sample_id"]
    assert (len(got), got[9].as_py(), got[65_999].as_py()) == (66_000, "9", "65999")


def test_files_that_are_not_logs(tmp_path):
    (tmp_path / "text.eval").write_text("hello")
    (tmp_path / "empty.eval").write_bytes(b"")
    write(tmp_path / "zip.eval", [], header=False)
    (tmp_path / "log.json").write_text("{}")
    for name, message in [("text", "not a .eval log"), ("empty", "not a .eval log"), ("zip", "not an Inspect log")]:
        with pytest.raises(evalskim.LogError, match=message) as error:
            evalskim.read(tmp_path / f"{name}.eval")
        assert f"{name}.eval" in str(error.value)
    with pytest.raises(evalskim.LogError, match="log convert"):
        evalskim.read(tmp_path / "log.json")
    with pytest.raises(FileNotFoundError, match="missing.eval"):
        evalskim.samples(tmp_path / "missing.eval")


def test_chunked_samples_are_refused(tmp_path):
    log = write(tmp_path / "a.eval", [json.dumps(sample()), "[]"], names=["samples/a_epoch_1/sample.json", "samples/a_epoch_1/messages/0.json"])
    with pytest.raises(evalskim.LogError, match="stored in chunks"):
        evalskim.samples(log)


def test_an_error_names_the_sample(tmp_path):
    log = write(tmp_path / "a.eval", [json.dumps(sample()), '{"id": "b", "messages": [}'], names=["samples/a_epoch_1.json", "samples/b_epoch_1.json"])
    with pytest.raises(evalskim.LogError, match=r"a\.eval: samples/b_epoch_1\.json: .*byte 25"):
        evalskim.messages(log)


def test_bad_arguments():
    with pytest.raises(ValueError, match="no column 'txt'. The columns are: log_file"):
        evalskim.messages(LOGS[0], columns=["txt"])
    with pytest.raises(TypeError, match="must be a list"):
        evalskim.messages(LOGS[0], columns="text")
    with pytest.raises(ValueError, match="at least one column"):
        evalskim.messages(LOGS[0], columns=[])
    with pytest.raises(ValueError, match="1 or more"):
        evalskim.messages(LOGS[0], threads=0)
    with pytest.raises(ValueError, match="no table 'events'"):
        evalskim.iter_tables("events", LOGS[0])


@pytest.mark.parametrize("name", evalskim.Tables._fields)
def test_every_column_alone_matches_the_full_table(name):
    for log in LOGS:
        full = getattr(evalskim, name)(log).to_pyarrow()
        assert full.column_names == evalskim.column_names(name)
        for column in full.column_names:
            alone = getattr(evalskim, name)(log, columns=[column]).to_pyarrow()
            assert alone.column_names == [column]
            assert alone[column].to_pylist() == full[column].to_pylist(), column


def test_pieces_folders_and_thread_counts_agree(tmp_path):
    big = [sample(i, messages=[{"role": "user", "content": f"{i} " * 400_000}] * 4) for i in range(24)]
    write(tmp_path / "b.eval", big)
    (tmp_path / "sub").mkdir()
    write(tmp_path / "sub" / "c.eval", [sample(messages=[{"role": "user", "content": "last"}])])
    want = rows(evalskim.messages(tmp_path, threads=1))
    assert len(want) == 24 * 4 + 1 and want[-1]["text"] == "last"
    assert [Path(r["log_file"]).name for r in want[-2:]] == ["b.eval", "c.eval"]
    assert rows(evalskim.messages([tmp_path / "b.eval", str(tmp_path / "sub")], threads=8)) == want
    pieces = list(evalskim.iter_tables("messages", tmp_path, threads=2))
    assert len(pieces) > 2
    assert [r for p in pieces for r in rows(p)] == want


def test_medium_log_splits_work_without_splitting_samples(tmp_path):
    # About 1 MB unpacked. Previously all of it went to a single worker.
    messages = [{"role": "user", "content": "a" * 32_000}, {"role": "assistant", "content": "done"}]
    log = write(tmp_path / "medium.eval", [sample(i, messages=messages) for i in range(36)])
    pieces = list(evalskim.iter_tables("messages", log, ["sample_id", "message_index"], threads=1))
    assert len(pieces) > 1
    assert all(len(piece) % 2 == 0 for piece in pieces)
    want = [{"sample_id": str(i), "message_index": index} for i in range(36) for index in [0, 1]]
    assert [row for piece in pieces for row in rows(piece)] == want
    assert rows(evalskim.messages(log, ["sample_id", "message_index"], threads=4)) == want
    assert list(evalskim.iter_tables("tool_calls", log, threads=3)) == []


def test_pandas_polars_and_pyarrow_agree():
    table = evalskim.scores(LOGS[0])
    want = rows(table)
    assert table.to_polars().to_dicts() == want
    frame = table.to_pandas()
    assert list(frame["scorer"]) == [r["scorer"] for r in want]
    assert repr(table).startswith(f"<evalskim.Table: {len(want)} rows, columns log_file, ")
    assert table.nbytes > 0


@pytest.mark.parametrize("log", LOGS, ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_damaged_bytes_raise_log_error(log, tmp_path):
    good = log.read_bytes()
    want = [[row | {"log_file": ""} for row in rows(t)] for t in evalskim.read(log)]
    r = random.Random(1)
    bad = tmp_path / log.name
    caught = 0
    for _ in range(200):
        data = bytearray(good)
        if r.random() < 0.2:
            del data[r.randrange(len(data)) :]
        for _ in range(r.randrange(1, 4)):
            if data:
                data[r.randrange(len(data))] = r.randrange(256)
        bad.write_bytes(data)
        try:
            tables = evalskim.read(bad)
        except evalskim.LogError:
            caught += 1
        else:
            # The list of members has no checksum, so damage there can hide a sample. What is
            # returned must still be right.
            for got, rows_wanted in zip(tables, want):
                for row in rows(got):
                    assert row | {"log_file": ""} in rows_wanted
    assert caught > 100


def test_to_pyarrow_does_not_load_pandas():
    code = f"import sys, evalskim; evalskim.scores({str(LOGS[0])!r}).to_pyarrow(); print('pandas' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "False", done.stderr


def test_ctrl_c_stops_a_long_read(tmp_path):
    big = write(tmp_path / "a.eval", [sample(i, store={"x": "y" * 30_000_000}) for i in range(8)])
    code = f"""
import _thread, threading, time, evalskim
threading.Timer(0.3, _thread.interrupt_main).start()
try:
    while True:
        evalskim.samples([{str(big)!r}] * 40, threads=2)
except KeyboardInterrupt:
    print("stopped")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert done.stdout.strip() == "stopped", done.stderr
