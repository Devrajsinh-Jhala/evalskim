//! Column builders. Text is decoded directly into the buffer Arrow will use.

use std::sync::Arc;

use arrow_array::types::Int32Type;
use arrow_array::{ArrayRef, DictionaryArray, Float64Array, Int32Array, Int64Array, LargeStringArray, RecordBatch};
use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Samples,
    Messages,
    ToolCalls,
    Scores,
}

#[derive(Clone, Copy)]
enum Type {
    Text,
    Int,
    Float,
}
use Type::{Float, Int, Text};

/// Defines a table's columns and a constant for each one's position.
macro_rules! columns {
    ($module:ident: $($constant:ident $name:literal $type:ident,)*) => {
        pub mod $module {
            #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
            enum Position { $($constant,)* }
            $(pub const $constant: usize = Position::$constant as usize;)*
            pub(super) const ALL: &[(&str, super::Type)] = &[$(($name, super::$type),)*];
        }
    };
}

columns! { samples:
    UUID "uuid" Text,
    INPUT "input" Text,
    TARGET "target" Text,
    MESSAGE_COUNT "message_count" Int,
    TOOL_CALL_COUNT "tool_call_count" Int,
    INPUT_TOKENS "input_tokens" Int,
    OUTPUT_TOKENS "output_tokens" Int,
    TOTAL_TOKENS "total_tokens" Int,
    TOTAL_TIME "total_time" Float,
    WORKING_TIME "working_time" Float,
    STARTED_AT "started_at" Text,
    COMPLETED_AT "completed_at" Text,
    ERROR "error" Text,
    LIMIT "limit" Text,
    METADATA "metadata" Text,
}

columns! { messages:
    INDEX "message_index" Int,
    ID "message_id" Text,
    ROLE "role" Text,
    SOURCE "source" Text,
    MODEL "model" Text,
    TEXT "text" Text,
    REASONING "reasoning" Text,
    TOOL_CALL_COUNT "tool_call_count" Int,
    TOOL_CALL_ID "tool_call_id" Text,
    FUNCTION "function" Text,
    ERROR_TYPE "error_type" Text,
    ERROR "error" Text,
}

columns! { tool_calls:
    MESSAGE_INDEX "message_index" Int,
    INDEX "call_index" Int,
    ID "tool_call_id" Text,
    FUNCTION "function" Text,
    ARGUMENTS "arguments" Text,
    PARSE_ERROR "parse_error" Text,
}

columns! { scores:
    SCORER "scorer" Text,
    VALUE "value" Text,
    VALUE_TYPE "value_type" Text,
    VALUE_NUMBER "value_number" Float,
    ANSWER "answer" Text,
    EXPLANATION "explanation" Text,
    METADATA "metadata" Text,
}

/// Columns every table starts with: which log and which sample a row came from.
const SHARED: [&str; 3] = ["log_file", "sample_id", "epoch"];

impl Kind {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "samples" => Kind::Samples,
            "messages" => Kind::Messages,
            "tool_calls" => Kind::ToolCalls,
            "scores" => Kind::Scores,
            _ => return None,
        })
    }

    fn own(self) -> &'static [(&'static str, Type)] {
        match self {
            Kind::Samples => samples::ALL,
            Kind::Messages => messages::ALL,
            Kind::ToolCalls => tool_calls::ALL,
            Kind::Scores => scores::ALL,
        }
    }

    pub fn column_names(self) -> impl Iterator<Item = &'static str> {
        SHARED.into_iter().chain(self.own().iter().map(|c| c.0))
    }
}

/// Which table to build, and which of its columns.
#[derive(Clone, Debug)]
pub struct Spec {
    pub kind: Kind,
    shared: [bool; 3],
    own: Vec<bool>,
}

impl Spec {
    pub fn new(kind: Kind, columns: Option<&[String]>) -> Result<Self> {
        if let Some(columns) = columns {
            if columns.is_empty() {
                return Err(Error::Argument("columns is empty: name at least one column".into()));
            }
            if let Some(bad) = columns.iter().find(|c| !kind.column_names().any(|n| n == c.as_str())) {
                let known: Vec<_> = kind.column_names().collect();
                return Err(Error::Argument(format!("no column '{bad}'. The columns are: {}", known.join(", "))));
            }
        }
        let on = |name: &str| columns.is_none_or(|c| c.iter().any(|c| c == name));
        Ok(Self { kind, shared: SHARED.map(on), own: kind.own().iter().map(|c| on(c.0)).collect() })
    }

    pub fn schema(&self) -> SchemaRef {
        let mut fields = Vec::new();
        for (name, on) in SHARED.into_iter().zip(self.shared) {
            if on {
                fields.push(Field::new(name, shared_type(name), false));
            }
        }
        for (&(name, ty), &on) in self.kind.own().iter().zip(&self.own) {
            if on {
                let ty = match ty {
                    Text => DataType::LargeUtf8,
                    Int => DataType::Int64,
                    Float => DataType::Float64,
                };
                fields.push(Field::new(name, ty, true));
            }
        }
        Arc::new(Schema::new(fields))
    }
}

fn shared_type(name: &str) -> DataType {
    match name {
        "log_file" => DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::LargeUtf8)),
        "sample_id" => DataType::LargeUtf8,
        _ => DataType::Int64,
    }
}

/// Strings end to end, with where each one stops.
struct Strings {
    data: Vec<u8>,
    ends: Vec<i64>,
}

impl Strings {
    fn new() -> Self {
        Self { data: Vec::new(), ends: vec![0] }
    }

    fn open_at(&self) -> usize {
        self.ends[self.ends.len() - 1] as usize
    }

    fn close(&mut self) {
        self.ends.push(self.data.len() as i64);
    }

    fn truncate(&mut self, rows: usize) {
        self.ends.truncate(rows + 1);
        self.data.truncate(self.open_at());
    }

    fn finish(mut self, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        // Growing by doubling can leave half the buffer unused.
        self.data.shrink_to_fit();
        self.ends.shrink_to_fit();
        let ends = OffsetBuffer::new(ScalarBuffer::from(self.ends));
        let array = LargeStringArray::try_new(ends, Buffer::from_vec(self.data), nulls);
        Ok(Arc::new(array.map_err(|_| Error::Format("the log has text that is not valid UTF-8".into()))?))
    }
}

enum Values {
    Text(Strings),
    Int(Vec<i64>, i64),
    Float(Vec<f64>, f64),
}

struct Column {
    on: bool,
    /// Whether the row being built has a value here.
    set: bool,
    valid: Vec<bool>,
    values: Values,
}

pub struct Table {
    spec: Spec,
    rows: usize,
    files: Vec<i32>,
    ids: Strings,
    epochs: Vec<i64>,
    columns: Vec<Column>,
}

impl Table {
    pub fn new(spec: &Spec) -> Self {
        let column = |(&(_, ty), &on): (&(&str, Type), &bool)| Column {
            on,
            set: false,
            valid: Vec::new(),
            values: match ty {
                Text => Values::Text(Strings::new()),
                Int => Values::Int(Vec::new(), 0),
                Float => Values::Float(Vec::new(), 0.0),
            },
        };
        let columns = spec.kind.own().iter().zip(&spec.own).map(column).collect();
        Self { spec: spec.clone(), rows: 0, files: Vec::new(), ids: Strings::new(), epochs: Vec::new(), columns }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn wants(&self, column: usize) -> bool {
        self.columns[column].on
    }

    /// The buffer for this row's text in `column`, emptied. `None` if the column isn't wanted.
    pub fn text(&mut self, column: usize) -> Option<&mut Vec<u8>> {
        let column = &mut self.columns[column];
        let Values::Text(strings) = &mut column.values else { unreachable!("not a text column") };
        if !column.on {
            return None;
        }
        column.set = true;
        let start = strings.open_at();
        strings.data.truncate(start);
        Some(&mut strings.data)
    }

    /// Where this row's text in `column` starts in its buffer.
    pub fn text_start(&self, column: usize) -> usize {
        match &self.columns[column].values {
            Values::Text(strings) => strings.open_at(),
            _ => unreachable!("not a text column"),
        }
    }

    /// The buffer behind a text column, with this row's text so far at its end.
    pub fn buffer(&mut self, column: usize) -> &mut Vec<u8> {
        match &mut self.columns[column].values {
            Values::Text(strings) => &mut strings.data,
            _ => unreachable!("not a text column"),
        }
    }

    pub fn has(&self, column: usize) -> bool {
        self.columns[column].set
    }

    /// Marks this row's text as present, whatever `buffer` holds.
    pub fn keep(&mut self, column: usize) {
        self.columns[column].set = true;
    }

    pub fn put_text(&mut self, column: usize, value: &[u8]) {
        if let Some(out) = self.text(column) {
            out.extend_from_slice(value);
        }
    }

    pub fn put_int(&mut self, column: usize, value: i64) {
        let column = &mut self.columns[column];
        let Values::Int(_, now) = &mut column.values else { unreachable!("not an integer column") };
        *now = value;
        column.set = true;
    }

    pub fn put_float(&mut self, column: usize, value: f64) {
        let column = &mut self.columns[column];
        let Values::Float(_, now) = &mut column.values else { unreachable!("not a float column") };
        *now = value;
        column.set = true;
    }

    pub fn clear(&mut self, column: usize) {
        let _ = self.text(column);
        self.columns[column].set = false;
    }

    /// Ends the row. Columns nobody set become null.
    pub fn end_row(&mut self) {
        for column in self.columns.iter_mut().filter(|c| c.on) {
            match &mut column.values {
                Values::Text(strings) => strings.close(),
                Values::Int(all, now) => all.push(if column.set { *now } else { 0 }),
                Values::Float(all, now) => all.push(if column.set { *now } else { 0.0 }),
            }
            column.valid.push(column.set);
            column.set = false;
        }
        self.rows += 1;
    }

    /// Fills the shared columns for every row added since the last call.
    pub fn stamp(&mut self, file: usize, id: &[u8], epoch: i64) {
        if self.spec.shared[0] {
            self.files.resize(self.rows, file as i32);
        }
        if self.spec.shared[1] {
            while self.ids.ends.len() <= self.rows {
                self.ids.data.extend_from_slice(id);
                self.ids.close();
            }
        }
        if self.spec.shared[2] {
            self.epochs.resize(self.rows, epoch);
        }
    }

    /// Drops the rows after `rows`, and anything half written.
    pub fn rollback(&mut self, rows: usize) {
        for column in self.columns.iter_mut().filter(|c| c.on) {
            match &mut column.values {
                Values::Text(strings) => strings.truncate(rows),
                Values::Int(all, _) => all.truncate(rows),
                Values::Float(all, _) => all.truncate(rows),
            }
            column.valid.truncate(rows);
            column.set = false;
        }
        self.files.truncate(rows);
        self.epochs.truncate(rows);
        if self.spec.shared[1] {
            self.ids.truncate(rows);
        }
        self.rows = rows;
    }

    /// `names` holds the log file names that the `log_file` column points into.
    pub fn finish(self, names: &ArrayRef) -> Result<RecordBatch> {
        let mut arrays: Vec<ArrayRef> = Vec::new();
        if self.spec.shared[0] {
            let keys = Int32Array::from(self.files);
            arrays.push(Arc::new(DictionaryArray::<Int32Type>::try_new(keys, names.clone())?));
        }
        if self.spec.shared[1] {
            arrays.push(self.ids.finish(None)?);
        }
        if self.spec.shared[2] {
            arrays.push(Arc::new(Int64Array::from(self.epochs)));
        }
        for column in self.columns.into_iter().filter(|c| c.on) {
            let nulls = Some(NullBuffer::from(column.valid)).filter(|n| n.null_count() > 0);
            arrays.push(match column.values {
                Values::Text(strings) => strings.finish(nulls)?,
                Values::Int(all, _) => Arc::new(Int64Array::new(all.into(), nulls)),
                Values::Float(all, _) => Arc::new(Float64Array::new(all.into(), nulls)),
            });
        }
        Ok(RecordBatch::try_new(self.spec.schema(), arrays)?)
    }
}
