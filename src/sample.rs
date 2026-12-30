//! Turns one sample's JSON into table rows, reading only what the wanted columns need.

use std::collections::{HashMap, HashSet};
use std::io::Read;

use memchr::memmem;

use crate::Result;
use crate::json::{Json, Kind as Value};
use crate::table::{Kind, Spec, Table, messages as m, samples as s, scores as sc, tool_calls as tc};

/// Text Inspect stored once per sample and points to with `attachment://<key>`.
pub type Attachments = HashMap<Vec<u8>, Vec<u8>>;

const PREFIXES: [&[u8]; 2] = [b"attachment://", b"tc://"];

/// The tables being built. One that wasn't asked for is `None`.
pub struct Tables {
    samples: Option<Table>,
    messages: Option<Table>,
    tool_calls: Option<Table>,
    scores: Option<Table>,
}

impl Tables {
    pub fn new(specs: &[Spec]) -> Self {
        let find = |kind| specs.iter().find(|s| s.kind == kind).map(Table::new);
        Self { samples: find(Kind::Samples), messages: find(Kind::Messages), tool_calls: find(Kind::ToolCalls), scores: find(Kind::Scores) }
    }

    pub fn take(&mut self, kind: Kind) -> Option<Table> {
        match kind {
            Kind::Samples => self.samples.take(),
            Kind::Messages => self.messages.take(),
            Kind::ToolCalls => self.tool_calls.take(),
            Kind::Scores => self.scores.take(),
        }
    }

    fn each(&mut self) -> [&mut Option<Table>; 4] {
        [&mut self.samples, &mut self.messages, &mut self.tool_calls, &mut self.scores]
    }

    pub fn mark(&mut self) -> [usize; 4] {
        self.each().map(|t| t.as_ref().map_or(0, Table::rows))
    }

    pub fn rollback(&mut self, mark: [usize; 4]) {
        for (table, rows) in self.each().into_iter().zip(mark) {
            if let Some(table) = table {
                table.rollback(rows);
            }
        }
    }
}

/// References met while parsing: replaced if `known` has them, otherwise noted in `missing`.
struct Refs<'a> {
    known: &'a Attachments,
    missing: HashSet<Vec<u8>>,
}

impl Refs<'_> {
    /// Replaces the text from `start` on if all of it is a reference.
    fn resolve(&mut self, out: &mut Vec<u8>, start: usize) {
        let Some(key) = PREFIXES.iter().find_map(|p| out[start..].strip_prefix(*p)) else { return };
        match self.known.get(key) {
            Some(value) => {
                out.truncate(start);
                out.extend_from_slice(value);
            }
            None => {
                self.missing.insert(key.to_vec());
            }
        }
    }

    /// Replaces string values that are references, in the raw JSON from `start` on.
    fn resolve_json(&mut self, out: &mut Vec<u8>, start: usize) {
        if PREFIXES.iter().all(|p| memmem::find(&out[start..], p).is_none()) {
            return;
        }
        let raw = out.split_off(start);
        let mut copied = 0;
        let mut at = 0;
        while let Some(i) = memchr::memchr(b'"', &raw[at..]) {
            let open = at + i;
            // Find this string's closing quote.
            let mut close = open + 1;
            while close < raw.len() && raw[close] != b'"' {
                close += if raw[close] == b'\\' { 2 } else { 1 };
            }
            if close >= raw.len() {
                break;
            }
            at = close + 1;
            let is_key = raw[at..].iter().find(|b| !b.is_ascii_whitespace()) == Some(&b':');
            let Some(key) = PREFIXES.iter().find_map(|p| raw[open + 1..close].strip_prefix(*p)) else { continue };
            if is_key {
                continue;
            }
            match self.known.get(key) {
                Some(value) => {
                    out.extend_from_slice(&raw[copied..open]);
                    write_json_string(out, value);
                    copied = at;
                }
                None => {
                    self.missing.insert(key.to_vec());
                }
            }
        }
        out.extend_from_slice(&raw[copied..]);
    }
}

fn write_json_string(out: &mut Vec<u8>, text: &[u8]) {
    out.push(b'"');
    for &b in text {
        match b {
            b'"' | b'\\' => out.extend_from_slice(&[b'\\', b]),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0..0x20 => out.extend_from_slice(format!("\\u{b:04x}").as_bytes()),
            _ => out.push(b),
        }
    }
    out.push(b'"');
}

/// Adds one sample's rows to `tables`. Returns the attachment keys it needed but didn't have; if
/// there are any, collect them, roll back and call this again.
pub fn read<R: Read>(mut json: Json<R>, file: usize, tables: &mut Tables, known: &Attachments) -> Result<HashSet<Vec<u8>>> {
    let mut refs = Refs { known, missing: HashSet::new() };
    let mut id = Vec::new();
    let mut epoch = 0;
    let mut counts = Counts::default();

    json.object(|j, key| match key {
        b"id" => {
            id.clear();
            if j.kind()? == Value::String { j.string(&mut id) } else { j.raw(&mut id) }
        }
        b"epoch" => j.int().map(|n| epoch = n),
        b"messages" => read_messages(j, tables, &mut refs, &mut counts),
        b"scores" => read_scores(j, &mut tables.scores),
        // The oldest logs hold one unnamed score.
        b"score" => match &mut tables.scores {
            Some(table) if !j.null()? => read_score(j, table),
            Some(_) => Ok(()),
            None => j.skip(),
        },
        _ => match &mut tables.samples {
            Some(table) => read_sample_field(j, key, table, &mut refs),
            None => j.skip(),
        },
    })?;
    json.finish()?;

    if let Some(table) = &mut tables.samples {
        table.put_int(s::MESSAGE_COUNT, counts.messages);
        table.put_int(s::TOOL_CALL_COUNT, counts.tool_calls);
        table.end_row();
    }
    for table in tables.each().into_iter().flatten() {
        table.stamp(file, &id, epoch);
    }
    Ok(refs.missing)
}

/// Collects the attachments named in `keys`.
pub fn read_attachments<R: Read>(mut json: Json<R>, keys: &HashSet<Vec<u8>>) -> Result<Attachments> {
    let mut found = Attachments::new();
    let mut collect = |j: &mut Json<R>| {
        if j.null()? {
            return Ok(());
        }
        j.object(|j, key| {
            if !keys.contains(key) {
                return j.skip();
            }
            let mut value = Vec::new();
            j.string(&mut value)?;
            found.insert(key.to_vec(), value);
            Ok(())
        })
    };
    json.object(|j, key| match key {
        b"attachments" => collect(j),
        // Where the oldest logs kept them.
        b"transcript" if j.kind()? == Value::Object => j.object(|j, key| if key == b"content" { collect(j) } else { j.skip() }),
        _ => j.skip(),
    })?;
    json.finish()?;
    Ok(found)
}

#[derive(Default)]
struct Counts {
    messages: i64,
    tool_calls: i64,
}

/// Writes a string as text, `null` as null, and anything else as its JSON.
fn put<R: Read>(j: &mut Json<R>, table: &mut Table, column: usize) -> Result<()> {
    if !table.wants(column) {
        return j.skip();
    }
    if j.null()? {
        table.clear(column);
        return Ok(());
    }
    let string = j.kind()? == Value::String;
    let out = table.text(column).expect("checked above");
    if string { j.string(out) } else { j.raw(out) }
}

/// Like `put`, with attachment references replaced.
fn put_resolved<R: Read>(j: &mut Json<R>, table: &mut Table, column: usize, refs: &mut Refs) -> Result<()> {
    let string = j.kind()? == Value::String;
    put(j, table, column)?;
    let start = table.text_start(column);
    if table.wants(column) && table.has(column) {
        let out = table.buffer(column);
        if string { refs.resolve(out, start) } else { refs.resolve_json(out, start) }
    }
    Ok(())
}

fn read_sample_field<R: Read>(j: &mut Json<R>, key: &[u8], table: &mut Table, refs: &mut Refs) -> Result<()> {
    match key {
        b"uuid" => put(j, table, s::UUID),
        b"input" => put_resolved(j, table, s::INPUT, refs),
        b"target" => put(j, table, s::TARGET),
        b"metadata" => put(j, table, s::METADATA),
        b"started_at" => put(j, table, s::STARTED_AT),
        b"completed_at" => put(j, table, s::COMPLETED_AT),
        b"total_time" | b"working_time" => {
            if !j.null()? {
                let column = if key == b"total_time" { s::TOTAL_TIME } else { s::WORKING_TIME };
                table.put_float(column, j.float()?);
            }
            Ok(())
        }
        b"error" | b"limit" => {
            if j.null()? {
                return Ok(());
            }
            let (field, column): (&[u8], _) = if key == b"error" { (b"message", s::ERROR) } else { (b"type", s::LIMIT) };
            j.object(|j, key| if key == field { put(j, table, column) } else { j.skip() })
        }
        b"model_usage" => {
            let mut sums = [0i64; 3];
            if !j.null()? {
                j.object(|j, _model| {
                    j.object(|j, key| {
                        let sum = match key {
                            b"input_tokens" => &mut sums[0],
                            b"output_tokens" => &mut sums[1],
                            b"total_tokens" => &mut sums[2],
                            _ => return j.skip(),
                        };
                        if !j.null()? {
                            *sum = sum.saturating_add(j.int()?);
                        }
                        Ok(())
                    })
                })?;
            }
            for (column, sum) in [s::INPUT_TOKENS, s::OUTPUT_TOKENS, s::TOTAL_TOKENS].into_iter().zip(sums) {
                table.put_int(column, sum);
            }
            Ok(())
        }
        _ => j.skip(),
    }
}

fn read_messages<R: Read>(j: &mut Json<R>, tables: &mut Tables, refs: &mut Refs, counts: &mut Counts) -> Result<()> {
    let Tables { samples, messages, tool_calls, .. } = tables;
    if messages.is_none()
        && tool_calls.is_none()
        && samples.as_ref().is_none_or(|t| !t.wants(s::MESSAGE_COUNT) && !t.wants(s::TOOL_CALL_COUNT))
    {
        return j.skip();
    }
    if j.null()? {
        return Ok(());
    }
    *counts = Counts::default();
    j.array(|j| {
        let index = counts.messages;
        let mut calls = 0;
        j.object(|j, key| {
            if key == b"tool_calls" {
                if !j.null()? {
                    j.array(|j| {
                        read_tool_call(j, tool_calls, refs, index, calls)?;
                        calls += 1;
                        Ok(())
                    })?;
                }
                return Ok(());
            }
            let Some(table) = messages else { return j.skip() };
            match key {
                b"id" => put(j, table, m::ID),
                b"role" => put(j, table, m::ROLE),
                b"source" => put(j, table, m::SOURCE),
                b"model" => put(j, table, m::MODEL),
                b"content" => read_content(j, table, refs),
                b"tool_call_id" => put(j, table, m::TOOL_CALL_ID),
                b"function" => put(j, table, m::FUNCTION),
                b"error" => {
                    if j.null()? {
                        return Ok(());
                    }
                    j.object(|j, key| match key {
                        b"type" => put(j, table, m::ERROR_TYPE),
                        b"message" => put(j, table, m::ERROR),
                        _ => j.skip(),
                    })
                }
                // How older logs wrote a tool's error: a plain string.
                b"tool_error" => {
                    if j.kind()? != Value::String {
                        return j.skip();
                    }
                    table.put_text(m::ERROR_TYPE, b"unknown");
                    put(j, table, m::ERROR)
                }
                _ => j.skip(),
            }
        })?;
        if let Some(table) = messages {
            table.put_int(m::INDEX, index);
            table.put_int(m::TOOL_CALL_COUNT, calls);
            table.end_row();
        }
        counts.messages += 1;
        counts.tool_calls += calls;
        Ok(())
    })
}

/// Content is a string, or a list of parts of which the text and reasoning ones are kept.
fn read_content<R: Read>(j: &mut Json<R>, table: &mut Table, refs: &mut Refs) -> Result<()> {
    if j.kind()? != Value::Array {
        return put_resolved(j, table, m::TEXT, refs);
    }
    let targets: [(&[u8], usize); 2] = [(b"text", m::TEXT), (b"reasoning", m::REASONING)];
    if targets.iter().all(|t| !table.wants(t.1)) {
        return j.skip();
    }
    // A list always has a text, if an empty one. Reasoning stays null unless there is some.
    let _ = table.text(m::TEXT);
    let mut parts = [0usize; 2];
    j.array(|j| {
        // `type` can come after the text, so write the text first and take it back if it's not wanted.
        let mut kind = None;
        let mut from = [None; 2];
        j.object(|j, key| {
            if key == b"type" {
                let mut name = Vec::new();
                j.string(&mut name)?;
                kind = targets.iter().position(|t| t.0 == name);
                return Ok(());
            }
            let Some(i) = targets.iter().position(|t| t.0 == key) else { return j.skip() };
            let column = targets[i].1;
            if !table.wants(column) || j.kind()? != Value::String {
                return j.skip();
            }
            let out = table.buffer(column);
            let start = *from[i].get_or_insert(out.len());
            out.truncate(start);
            if parts[i] > 0 {
                out.push(b'\n');
            }
            let start = out.len();
            j.string(out)?;
            refs.resolve(out, start);
            Ok(())
        })?;
        for i in 0..2 {
            let Some(start) = from[i] else { continue };
            if kind == Some(i) {
                parts[i] += 1;
                table.keep(targets[i].1);
            } else {
                table.buffer(targets[i].1).truncate(start);
            }
        }
        Ok(())
    })
}

fn read_tool_call<R: Read>(j: &mut Json<R>, table: &mut Option<Table>, refs: &mut Refs, message: i64, index: i64) -> Result<()> {
    let Some(table) = table else { return j.skip() };
    j.object(|j, key| match key {
        b"id" => put(j, table, tc::ID),
        b"function" => put(j, table, tc::FUNCTION),
        b"arguments" => put_resolved(j, table, tc::ARGUMENTS, refs),
        b"parse_error" => put(j, table, tc::PARSE_ERROR),
        _ => j.skip(),
    })?;
    table.put_int(tc::MESSAGE_INDEX, message);
    table.put_int(tc::INDEX, index);
    table.end_row();
    Ok(())
}

fn read_scores<R: Read>(j: &mut Json<R>, table: &mut Option<Table>) -> Result<()> {
    let Some(table) = table else { return j.skip() };
    if j.null()? {
        return Ok(());
    }
    j.object(|j, scorer| {
        table.put_text(sc::SCORER, scorer);
        read_score(j, table)
    })
}

fn read_score<R: Read>(j: &mut Json<R>, table: &mut Table) -> Result<()> {
    j.object(|j, key| match key {
        b"value" => {
            let name: &[u8] = match j.kind()? {
                Value::String => b"str",
                Value::Number => b"number",
                Value::Bool => b"bool",
                Value::Array => b"list",
                Value::Object => b"dict",
                Value::Null => b"null",
            };
            table.put_text(sc::VALUE_TYPE, name);
            if name != b"number" && name != b"bool" {
                return put(j, table, sc::VALUE);
            }
            let mut word = Vec::new();
            j.raw(&mut word)?;
            table.put_text(sc::VALUE, &word);
            table.put_float(
                sc::VALUE_NUMBER,
                match &word[..] {
                    b"true" => 1.0,
                    b"false" => 0.0,
                    number => Json::with_buffer(number, 64).float()?,
                },
            );
            Ok(())
        }
        b"answer" => put(j, table, sc::ANSWER),
        b"explanation" => put(j, table, sc::EXPLANATION),
        b"metadata" => put(j, table, sc::METADATA),
        _ => j.skip(),
    })?;
    table.end_row();
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, LargeStringArray};

    use super::*;

    /// A sample that reaches every branch of the reader.
    const SAMPLE: &str = r#"{"id": "a", "epoch": 1, "uuid": "u", "input": "tc://k", "target": ["x"], "messages": [
        {"id": null, "role": "tool", "content": "attachment://k", "tool_call_id": "1", "function": "f", "error": {"type": "timeout", "message": "m"}},
        {"role": "assistant", "content": [{"type": "text", "text": "a\u00e9\ud83d\ude00"}, {"reasoning": "attachment://k", "type": "reasoning"}, {"type": "image", "image": "i"}],
         "tool_calls": [{"id": "1", "function": "f", "arguments": {"a": [1, "tc://k", null]}, "parse_error": null}], "tool_error": "e"}],
        "scores": {"s": {"value": 1.5, "answer": "A", "metadata": {"k": NaN}}, "t": {"value": [true]}}, "score": {"value": false}, "metadata": {},
        "model_usage": {"m": {"input_tokens": 1, "total_tokens": 2}}, "total_time": 1.0, "error": {"message": "e"}, "limit": {"type": "token"},
        "transcript": {"content": {"k": "v"}}, "attachments": {"k": "v\n"}}"#;

    fn read_all(text: &[u8], buffer: usize) -> Result<Vec<usize>> {
        let kinds = [Kind::Samples, Kind::Messages, Kind::ToolCalls, Kind::Scores];
        let specs = kinds.map(|k| Spec::new(k, None).unwrap());
        let mut tables = Tables::new(&specs);
        let json = || Json::with_buffer(text, buffer);
        let mark = tables.mark();
        let missing = read(json(), 0, &mut tables, &Attachments::new())?;
        if !missing.is_empty() {
            let found = read_attachments(json(), &missing)?;
            tables.rollback(mark);
            read(json(), 0, &mut tables, &found)?;
        }
        let names: ArrayRef = Arc::new(LargeStringArray::from(vec!["log"]));
        kinds.into_iter().map(|k| Ok(tables.take(k).unwrap().finish(&names)?.num_rows())).collect()
    }

    #[test]
    fn the_whole_sample_reads() {
        for buffer in 1..200 {
            assert_eq!(read_all(SAMPLE.as_bytes(), buffer).unwrap(), [1, 2, 1, 3]);
        }
    }

    /// Broken input must give an error or some rows, never a panic or an endless loop.
    #[test]
    fn broken_samples_never_panic() {
        const PIECES: [&[u8]; 18] = [
            b"\"",
            b"\\",
            b"{",
            b"}",
            b"[",
            b"]",
            b",",
            b":",
            b"null",
            b"NaN",
            b"\\ud800",
            b"\xff",
            b"attachment://",
            b"tc://",
            b"1e999",
            b"\0",
            b"",
            b"-",
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % below as u64) as usize
        };
        let mut errors = 0;
        for _ in 0..60_000 {
            let mut text = SAMPLE.as_bytes().to_vec();
            for _ in 0..1 + random(3) {
                let at = random(text.len());
                let end = (at + random(4)).min(text.len());
                text.splice(at..end, PIECES[random(PIECES.len())].iter().copied());
            }
            errors += read_all(&text, 1 + random(300)).is_err() as usize;
        }
        assert!((10_000..60_000).contains(&errors), "{errors}");
    }
}
