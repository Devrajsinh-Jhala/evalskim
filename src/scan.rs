//! Finds the samples in a set of logs and reads them on several threads.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use arrow_array::{ArrayRef, LargeStringArray, RecordBatch};

use crate::json::{Json, Kind as Value};
use crate::sample::{self, Attachments, Tables};
use crate::table::Spec;
use crate::zip::{self, Entry};
use crate::{Error, Result};

const MIN_UNIT: u64 = 256 * 1024;
const MAX_UNIT: u64 = 16 * 1024 * 1024;

/// Most of a sample held at once. Text that is kept goes straight on to its column.
const BUFFER: u64 = 128 * 1024;

struct Sample {
    file: usize,
    entry: Entry,
}

struct Unit {
    samples: Range<usize>,
    bytes: u64,
}

/// The samples of one or more logs, in order, split into units of work.
pub struct Scan {
    files: Vec<PathBuf>,
    names: ArrayRef,
    samples: Vec<Sample>,
    units: Vec<Unit>,
}

static NEVER: AtomicBool = AtomicBool::new(false);

impl Scan {
    pub fn new(files: Vec<PathBuf>) -> Result<Self> {
        let mut samples = Vec::new();
        let mut total = 0u64;
        for (file, path) in files.iter().enumerate() {
            for entry in samples_in(path).map_err(|e| e.within(path.display()))? {
                total = total.saturating_add(entry.size);
                samples.push(Sample { file, entry });
            }
        }
        // Keep several workers busy even on a few MB of logs. The lower bound
        // amortizes opening files and building Arrow batches for tiny samples.
        let target = (total / 16).clamp(MIN_UNIT, MAX_UNIT);
        let mut units = Vec::new();
        let mut start = 0;
        let mut bytes = 0u64;
        for (i, sample) in samples.iter().enumerate() {
            bytes = bytes.saturating_add(sample.entry.size);
            if bytes >= target || i + 1 == samples.len() {
                units.push(Unit { samples: start..i + 1, bytes });
                start = i + 1;
                bytes = 0;
            }
        }
        let names: LargeStringArray = files.iter().map(|p| Some(p.to_string_lossy())).collect();
        Ok(Self { files, names: Arc::new(names), samples, units })
    }

    pub fn units(&self) -> usize {
        self.units.len()
    }

    pub fn samples(&self) -> usize {
        self.samples.len()
    }

    /// Reads units `from..to` on up to `threads` threads. Returns, for each spec, one batch per
    /// unit in order. `tick` runs a few times a second; returning `false` cancels the read.
    pub fn read(
        &self,
        specs: &[Spec],
        from: usize,
        to: usize,
        threads: usize,
        mut tick: impl FnMut() -> bool,
    ) -> Result<Vec<Vec<RecordBatch>>> {
        let to = to.min(self.units.len());
        let count = to.saturating_sub(from);
        if count == 0 {
            return Ok(vec![Vec::new(); specs.len()]);
        }
        // No worker or channel for a small, single batch. Keep the polling path for
        // long reads so Python can still deliver Ctrl+C while a worker is busy.
        if count == 1 && self.units[from].bytes <= MIN_UNIT {
            return Ok(self
                .read_unit(from, specs, &NEVER)?
                .into_iter()
                .map(|b| if b.num_rows() == 0 { vec![] } else { vec![b] })
                .collect());
        }
        let next = AtomicUsize::new(from);
        let cancel = AtomicBool::new(false);
        let mut done: Vec<Option<Vec<RecordBatch>>> = (0..count).map(|_| None).collect();
        let mut failed: Option<(usize, Error)> = None;
        let mut interrupted = false;

        std::thread::scope(|scope| {
            let (send, receive) = mpsc::channel();
            for _ in 0..threads.clamp(1, count) {
                let (send, next, cancel) = (send.clone(), &next, &cancel);
                scope.spawn(move || {
                    while !cancel.load(Ordering::Relaxed) {
                        let unit = next.fetch_add(1, Ordering::Relaxed);
                        if unit >= to || send.send((unit, self.read_unit(unit, specs, cancel))).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(send);
            // Busy workers can finish batches faster than the timeout indefinitely.
            let interval = Duration::from_millis(100);
            let mut last_tick = Instant::now();
            loop {
                match receive.recv_timeout(interval.saturating_sub(last_tick.elapsed())) {
                    Ok((unit, Ok(batches))) => done[unit - from] = Some(batches),
                    Ok((unit, Err(error))) => {
                        // Report the first bad sample in log order. Later "cancelled" errors are ours.
                        if !cancel.swap(true, Ordering::Relaxed) || failed.as_ref().is_some_and(|f| unit < f.0 && !is_cancel(&error)) {
                            failed = Some((unit, error));
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
                if last_tick.elapsed() >= interval {
                    if !interrupted && !tick() {
                        interrupted = true;
                        cancel.store(true, Ordering::Relaxed);
                    }
                    last_tick = Instant::now();
                }
            }
        });

        if interrupted {
            return Err(Error::Cancelled);
        }
        if let Some((_, error)) = failed {
            return Err(error);
        }
        let mut out: Vec<Vec<RecordBatch>> = specs.iter().map(|_| Vec::with_capacity(count)).collect();
        for batches in done.into_iter().flatten() {
            for (table, batch) in out.iter_mut().zip(batches) {
                if batch.num_rows() > 0 {
                    table.push(batch);
                }
            }
        }
        Ok(out)
    }

    fn read_unit(&self, unit: usize, specs: &[Spec], cancel: &AtomicBool) -> Result<Vec<RecordBatch>> {
        let mut tables = Tables::new(specs);
        for samples in self.samples[self.units[unit].samples.clone()].chunk_by(|a, b| a.file == b.file) {
            let file = samples[0].file;
            let path = &self.files[file];
            let log = File::open(path).map_err(|e| Error::from(e).within(path.display()))?;
            for Sample { entry, .. } in samples {
                read_sample(&log, file, entry, &mut tables, cancel).map_err(|e| e.within(&entry.name).within(path.display()))?;
            }
        }
        specs.iter().map(|spec| tables.take(spec.kind).expect("one table per spec").finish(&self.names)).collect()
    }
}

fn is_cancel(error: &Error) -> bool {
    matches!(error.root(), Error::Io(e) if e.to_string() == zip::CANCELLED)
}

fn read_sample(log: &File, file: usize, entry: &Entry, tables: &mut Tables, cancel: &AtomicBool) -> Result<()> {
    let json = |log| Ok::<_, Error>(Json::with_buffer(entry.open(log, cancel)?, entry.size.min(BUFFER) as usize + 1));
    let mark = tables.mark();
    let missing = sample::read(json(log)?, file, tables, &Attachments::new())?;
    if missing.is_empty() {
        return Ok(());
    }
    // Attachments come after the messages that point to them, so fetch the few that are needed and
    // read the sample again. Most samples have none.
    let found = sample::read_attachments(json(log)?, &missing)?;
    if !found.is_empty() {
        tables.rollback(mark);
        sample::read(json(log)?, file, tables, &found)?;
    }
    Ok(())
}

/// A log's samples in the order Inspect returns them: by epoch, then id.
fn samples_in(path: &Path) -> Result<Vec<Entry>> {
    let log = File::open(path)?;
    let entries = zip::entries(&log)?;
    if !entries.iter().any(|e| e.name == "header.json" || e.name == "_journal/start.json") {
        return Err(Error::Format("not an Inspect log (it has no header)".into()));
    }
    // A sample that was run again is written again under the same name. The last one counts.
    let mut latest: HashMap<&str, &Entry> = HashMap::new();
    for entry in &entries {
        if entry.name.starts_with("samples/") && entry.name.ends_with(".json") {
            latest.insert(&entry.name, entry);
        }
    }

    let mut samples = Vec::with_capacity(latest.len());
    for entry in latest.into_values() {
        match split_name(&entry.name) {
            Some((id, epoch)) => samples.push((epoch, id.to_string(), entry)),
            None if entry.name.contains("_epoch_") => {
                return Err(Error::Format(format!("sample '{}' is stored in chunks, which this version can't read yet", entry.name)));
            }
            None => samples.push((0, entry.name.clone(), entry)),
        }
    }
    // Inspect sorts whole-number ids by value and text ids by character, but the member name
    // doesn't say which one "10" is. One sample does, and a dataset uses one kind.
    let digits = |id: &str| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit());
    if let Some((_, _, entry)) = samples.iter().find(|s| digits(&s.1)) {
        let kind = Json::with_buffer(entry.open(&log, &NEVER)?, 4096).first_value_kind(b"id")?;
        if kind != Some(Value::String) {
            for (_, id, _) in samples.iter_mut().filter(|s| digits(&s.1)) {
                *id = format!("{id:0>20}");
            }
        }
    }
    samples.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    Ok(samples.into_iter().map(|s| s.2.clone()).collect())
}

/// Splits `samples/{id}_epoch_{epoch}.json`. An id can contain anything, even a slash.
fn split_name(name: &str) -> Option<(&str, u64)> {
    let (id, epoch) = name.strip_prefix("samples/")?.strip_suffix(".json")?.rsplit_once("_epoch_")?;
    if epoch.bytes().all(|b| b.is_ascii_digit()) { Some((id, epoch.parse().ok()?)) } else { None }
}

/// The log's header as JSON text: what was run, its settings and its results.
pub fn header(path: &Path) -> Result<Vec<u8>> {
    let read = || {
        let log = File::open(path)?;
        let entries = zip::entries(&log)?;
        // A log that is still running, or that crashed, only has the start record.
        let find = |name: &str| entries.iter().rev().find(|e| e.name == name);
        let entry = find("header.json").or_else(|| find("_journal/start.json"));
        let entry = entry.ok_or_else(|| Error::Format("not an Inspect log (it has no header)".into()))?;
        let mut out = Vec::new();
        entry.open(&log, &NEVER)?.read_to_end(&mut out)?;
        Ok(out)
    };
    read().map_err(|e: Error| e.within(path.display()))
}

#[cfg(test)]
mod tests {
    use super::split_name;

    #[test]
    fn names_split_at_the_last_epoch() {
        assert_eq!(split_name("samples/a_epoch_2_epoch_1.json"), Some(("a_epoch_2", 1)));
        assert_eq!(split_name("samples/org/repo-1_epoch_3.json"), Some(("org/repo-1", 3)));
        assert_eq!(split_name("samples/_epoch_1.json"), Some(("", 1)));
        assert_eq!(split_name("samples/a_epoch_1/messages/0.json"), None);
    }
}
