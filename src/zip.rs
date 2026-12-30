//! Just enough of the zip format for `.eval` files: list the members, then stream one of them.
//!
//! Inspect splits large members into several zstd frames, which many zip readers stop after the
//! first of. The zstd decoder here reads every frame.

use std::fs::File;
use std::io::{BufReader, Error as IoError, ErrorKind, Read, Seek, SeekFrom, Take};
use std::sync::atomic::{AtomicBool, Ordering};

use flate2::read::DeflateDecoder;

use crate::{Error, Result};

/// What a read says when it stops because it was cancelled.
pub const CANCELLED: &str = "cancelled";

#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub size: u64,
    method: u16,
    crc: u32,
    packed: u64,
    offset: u64,
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

fn broken(why: &str) -> Error {
    Error::Format(format!("damaged zip file: {why}"))
}

/// Every member in the central directory, in file order. A name can appear twice.
pub fn entries(mut file: &File) -> Result<Vec<Entry>> {
    let len = file.seek(SeekFrom::End(0))?;

    // The end record is the last thing in the file, followed only by a comment of up to 64 KB.
    let tail_len = len.min(22 + 65535);
    file.seek(SeekFrom::Start(len - tail_len))?;
    let mut tail = vec![0; tail_len as usize];
    file.read_exact(&mut tail)?;
    let end = (0..tail.len().saturating_sub(21))
        .rev()
        .find(|&i| tail[i..].starts_with(b"PK\x05\x06") && i + 22 + u16_at(&tail, i + 20) as usize <= tail.len())
        .ok_or_else(|| Error::Format("not a .eval log (it is not a zip file, or it is cut off)".into()))?;

    let mut size = u32_at(&tail, end + 12) as u64;
    let mut start = u32_at(&tail, end + 16) as u64;
    let zip64 = u16_at(&tail, end + 10) == 0xFFFF || size == 0xFFFF_FFFF || start == 0xFFFF_FFFF;
    if zip64 && end >= 20 && tail[end - 20..].starts_with(b"PK\x06\x07") {
        file.seek(SeekFrom::Start(u64_at(&tail, end - 12)))?;
        let mut record = [0; 56];
        file.read_exact(&mut record)?;
        if !record.starts_with(b"PK\x06\x06") {
            return Err(broken("bad zip64 end record"));
        }
        size = u64_at(&record, 40);
        start = u64_at(&record, 48);
    }
    if start.checked_add(size).is_none_or(|end| end > len) {
        return Err(broken("the list of members is outside the file"));
    }

    file.seek(SeekFrom::Start(start))?;
    let mut dir = vec![0; size as usize];
    file.read_exact(&mut dir)?;
    let mut out = Vec::new();
    let mut at = 0;
    while at < dir.len() {
        let rest = &dir[at..];
        if rest.len() < 46 || !rest.starts_with(b"PK\x01\x02") {
            return Err(broken("bad entry in the list of members"));
        }
        let (name, extra) = (u16_at(rest, 28) as usize, u16_at(rest, 30) as usize);
        let total = 46 + name + extra + u16_at(rest, 32) as usize;
        if rest.len() < total {
            return Err(broken("bad entry in the list of members"));
        }
        let mut entry = Entry {
            name: String::from_utf8_lossy(&rest[46..46 + name]).into_owned(),
            method: u16_at(rest, 10),
            crc: u32_at(rest, 16),
            packed: u32_at(rest, 20) as u64,
            size: u32_at(rest, 24) as u64,
            offset: u32_at(rest, 42) as u64,
        };
        read_zip64_sizes(&mut entry, &rest[46 + name..46 + name + extra])?;
        out.push(entry);
        at += total;
    }
    Ok(out)
}

/// Large values live in an extra field, in a fixed order, only for the fields that overflowed.
fn read_zip64_sizes(entry: &mut Entry, mut extra: &[u8]) -> Result<()> {
    while extra.len() >= 4 {
        let (id, len) = (u16_at(extra, 0), u16_at(extra, 2) as usize);
        let Some(mut body) = extra.get(4..4 + len) else { break };
        if id == 1 {
            for field in [&mut entry.size, &mut entry.packed, &mut entry.offset] {
                if *field == 0xFFFF_FFFF {
                    if body.len() < 8 {
                        return Err(broken("bad zip64 sizes"));
                    }
                    *field = u64_at(body, 0);
                    body = &body[8..];
                }
            }
        }
        extra = &extra[4 + len..];
    }
    Ok(())
}

type Packed<'a> = BufReader<Take<&'a File>>;

enum Decoder<'a> {
    Stored(Packed<'a>),
    Deflate(DeflateDecoder<Packed<'a>>),
    Zstd(zstd::Decoder<'static, Packed<'a>>),
}

/// One member's contents. The size and CRC-32 are checked when the end is reached.
pub struct Member<'a> {
    decoder: Decoder<'a>,
    hash: crc32fast::Hasher,
    seen: u64,
    size: u64,
    crc: u32,
    cancel: &'a AtomicBool,
}

impl Entry {
    /// Starts reading this member. Setting `cancel` stops it at the next block. Members share the
    /// file's position, so read one at a time from each handle.
    pub fn open<'a>(&self, mut file: &'a File, cancel: &'a AtomicBool) -> Result<Member<'a>> {
        file.seek(SeekFrom::Start(self.offset))?;
        let mut header = [0; 30];
        file.read_exact(&mut header)?;
        if !header.starts_with(b"PK\x03\x04") {
            return Err(broken("a member is not where the list says"));
        }
        // The list of members has no checksum, but each member repeats its name.
        let mut name = vec![0; u16_at(&header, 26) as usize];
        file.read_exact(&mut name)?;
        if String::from_utf8_lossy(&name) != self.name {
            return Err(broken("a member's name differs from the one in the list"));
        }
        file.seek(SeekFrom::Current(u16_at(&header, 28) as i64))?;
        let body = BufReader::with_capacity(self.packed.clamp(1, 64 * 1024) as usize, file.take(self.packed));
        let decoder = match self.method {
            0 => Decoder::Stored(body),
            8 => Decoder::Deflate(DeflateDecoder::new(body)),
            93 => Decoder::Zstd(zstd::Decoder::with_buffer(body)?),
            other => return Err(Error::Format(format!("unsupported compression method {other}"))),
        };
        Ok(Member { decoder, hash: crc32fast::Hasher::new(), seen: 0, size: self.size, crc: self.crc, cancel })
    }
}

impl Read for Member<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(IoError::other(CANCELLED));
        }
        let n = match &mut self.decoder {
            Decoder::Stored(r) => r.read(buf)?,
            Decoder::Deflate(r) => r.read(buf)?,
            Decoder::Zstd(r) => r.read(buf)?,
        };
        self.hash.update(&buf[..n]);
        self.seen += n as u64;
        if n == 0 && !buf.is_empty() && (self.seen != self.size || self.hash.clone().finalize() != self.crc) {
            return Err(IoError::new(ErrorKind::InvalidData, "the data is damaged (its checksum does not match)"));
        }
        Ok(n)
    }
}
