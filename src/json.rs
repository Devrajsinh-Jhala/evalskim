//! A streaming JSON pull parser that keeps one fixed buffer.
//!
//! The caller drives it: ask for the keys it wants, `skip` the rest. Strings are decoded straight
//! into the caller's buffer. Two things differ from a general JSON library, both on purpose:
//!
//! - `NaN`, `Infinity` and `-Infinity` are accepted, because Inspect writes them in scores.
//! - A skipped value is only scanned for where it ends. It is not checked to be valid JSON.
//!
//! Skipping never recurses, so deeply nested input cannot overflow the stack.

use std::io::{ErrorKind, Read};

use memchr::memchr2;

use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Object,
    Array,
    String,
    Bool,
    Null,
    Number,
}

pub struct Json<R> {
    src: R,
    buf: Box<[u8]>,
    pos: usize,
    end: usize,
    /// Bytes consumed before `buf`, for error messages.
    base: u64,
    /// Spare key buffers, so nested objects don't allocate one each time.
    keys: Vec<Vec<u8>>,
    scratch: Vec<u8>,
}

/// Bytes that matter when looking for the end of an object or array.
const STRUCTURAL: [bool; 256] = {
    let mut table = [false; 256];
    table[b'"' as usize] = true;
    table[b'{' as usize] = true;
    table[b'}' as usize] = true;
    table[b'[' as usize] = true;
    table[b']' as usize] = true;
    table
};

impl<R: Read> Json<R> {
    /// `size` is the buffer's size in bytes. Any size works; larger ones mean fewer reads.
    pub fn with_buffer(src: R, size: usize) -> Self {
        Self { src, buf: vec![0; size.max(1)].into_boxed_slice(), pos: 0, end: 0, base: 0, keys: Vec::new(), scratch: Vec::new() }
    }

    fn error(&self, message: &str) -> Error {
        Error::Json { message: message.to_string(), offset: self.base + self.pos as u64 }
    }

    /// Refills the buffer once it is used up. `false` at the end of the input.
    fn fill(&mut self) -> Result<bool> {
        self.base += self.end as u64;
        self.pos = 0;
        self.end = 0;
        loop {
            match self.src.read(&mut self.buf) {
                Ok(n) => {
                    self.end = n;
                    return Ok(n > 0);
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e.into()),
            }
        }
    }

    fn byte(&mut self) -> Result<u8> {
        if self.pos == self.end && !self.fill()? {
            return Err(self.error("the JSON ends too early"));
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(b)
    }

    /// The next byte that isn't whitespace, without consuming it. `None` at the end.
    fn peek_or_end(&mut self) -> Result<Option<u8>> {
        loop {
            while self.pos < self.end {
                let b = self.buf[self.pos];
                if !matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    return Ok(Some(b));
                }
                self.pos += 1;
            }
            if !self.fill()? {
                return Ok(None);
            }
        }
    }

    fn peek(&mut self) -> Result<u8> {
        self.peek_or_end()?.ok_or_else(|| self.error("the JSON ends too early"))
    }

    fn token(&mut self) -> Result<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Ok(b)
    }

    fn expect(&mut self, want: u8) -> Result<()> {
        let got = self.peek()?;
        if got != want {
            return Err(self.error(&format!("expected '{}', found '{}'", want as char, got.escape_ascii())));
        }
        self.pos += 1;
        Ok(())
    }

    pub fn kind(&mut self) -> Result<Kind> {
        Ok(match self.peek()? {
            b'{' => Kind::Object,
            b'[' => Kind::Array,
            b'"' => Kind::String,
            b't' | b'f' => Kind::Bool,
            b'n' => Kind::Null,
            b'-' | b'0'..=b'9' | b'N' | b'I' => Kind::Number,
            _ => return Err(self.error("expected a JSON value")),
        })
    }

    /// Calls `f` with each key. `f` must consume exactly one value.
    pub fn object(&mut self, mut f: impl FnMut(&mut Self, &[u8]) -> Result<()>) -> Result<()> {
        self.expect(b'{')?;
        if self.peek()? == b'}' {
            self.pos += 1;
            return Ok(());
        }
        let mut key = self.keys.pop().unwrap_or_default();
        loop {
            key.clear();
            self.string(&mut key)?;
            self.expect(b':')?;
            f(self, &key)?;
            match self.token()? {
                b',' => {}
                b'}' => break,
                _ => return Err(self.error("expected ',' or '}'")),
            }
        }
        self.keys.push(key);
        Ok(())
    }

    /// Calls `f` once per item. `f` must consume exactly one value.
    pub fn array(&mut self, mut f: impl FnMut(&mut Self) -> Result<()>) -> Result<()> {
        self.expect(b'[')?;
        if self.peek()? == b']' {
            self.pos += 1;
            return Ok(());
        }
        loop {
            f(self)?;
            match self.token()? {
                b',' => {}
                b']' => return Ok(()),
                _ => return Err(self.error("expected ',' or ']'")),
            }
        }
    }

    /// Appends one decoded string to `out`.
    pub fn string(&mut self, out: &mut Vec<u8>) -> Result<()> {
        self.expect(b'"')?;
        loop {
            let chunk = &self.buf[self.pos..self.end];
            match memchr2(b'"', b'\\', chunk) {
                None => {
                    out.extend_from_slice(chunk);
                    if !self.fill()? {
                        return Err(self.error("a string has no end"));
                    }
                }
                Some(i) => {
                    let quote = chunk[i] == b'"';
                    out.extend_from_slice(&chunk[..i]);
                    self.pos += i + 1;
                    if quote {
                        return Ok(());
                    }
                    self.escape(out)?;
                }
            }
        }
    }

    /// Decodes one escape. The backslash is already consumed.
    fn escape(&mut self, out: &mut Vec<u8>) -> Result<()> {
        // A high surrogate still waiting for its other half.
        let mut high: Option<u32> = None;
        loop {
            let c = self.byte()?;
            if c == b'u' {
                let mut unit = 0u32;
                for _ in 0..4 {
                    let digit = self.byte()?;
                    let digit = (digit as char).to_digit(16).ok_or_else(|| self.error("a \\u escape needs four hex digits"))?;
                    unit = unit * 16 + digit;
                }
                match (high.take(), unit) {
                    (Some(h), 0xDC00..=0xDFFF) => {
                        push_char(out, 0x10000 + ((h - 0xD800) << 10) + (unit - 0xDC00));
                        return Ok(());
                    }
                    (lone, _) => {
                        if lone.is_some() {
                            push_char(out, 0xFFFD);
                        }
                        if !(0xD800..=0xDBFF).contains(&unit) {
                            // A lone low surrogate is no character either; push_char replaces it.
                            push_char(out, unit);
                            return Ok(());
                        }
                        high = Some(unit);
                    }
                }
                // Only another escape can complete the pair.
                if self.pos == self.end && !self.fill()? {
                    return Err(self.error("a string has no end"));
                }
                if self.buf[self.pos] != b'\\' {
                    push_char(out, 0xFFFD);
                    return Ok(());
                }
                self.pos += 1;
                continue;
            }
            if high.is_some() {
                push_char(out, 0xFFFD);
            }
            out.push(match c {
                b'"' | b'\\' | b'/' => c,
                b'n' => b'\n',
                b't' => b'\t',
                b'r' => b'\r',
                b'b' => 0x08,
                b'f' => 0x0C,
                _ => return Err(self.error("unknown escape in a string")),
            });
            return Ok(());
        }
    }

    /// Moves past one value without keeping it.
    pub fn skip(&mut self) -> Result<()> {
        self.pass::<false>(&mut Vec::new())
    }

    /// Appends the text of one value to `out`, exactly as the file has it.
    pub fn raw(&mut self, out: &mut Vec<u8>) -> Result<()> {
        self.pass::<true>(out)
    }

    fn pass<const COPY: bool>(&mut self, out: &mut Vec<u8>) -> Result<()> {
        match self.kind()? {
            Kind::String => self.pass_string::<COPY>(out),
            Kind::Object | Kind::Array => self.pass_container::<COPY>(out),
            _ => self.pass_scalar::<COPY>(out),
        }
    }

    fn pass_string<const COPY: bool>(&mut self, out: &mut Vec<u8>) -> Result<()> {
        self.pos += 1;
        if COPY {
            out.push(b'"');
        }
        loop {
            let chunk = &self.buf[self.pos..self.end];
            let hit = memchr2(b'"', b'\\', chunk);
            let take = hit.map_or(chunk.len(), |i| i + 1);
            let quote = hit.is_some_and(|i| chunk[i] == b'"');
            if COPY {
                out.extend_from_slice(&chunk[..take]);
            }
            self.pos += take;
            if quote {
                return Ok(());
            }
            if hit.is_some() {
                let escaped = self.byte()?;
                if COPY {
                    out.push(escaped);
                }
            } else if !self.fill()? {
                return Err(self.error("a string has no end"));
            }
        }
    }

    fn pass_container<const COPY: bool>(&mut self, out: &mut Vec<u8>) -> Result<()> {
        let mut depth = 0usize;
        loop {
            let chunk = &self.buf[self.pos..self.end];
            let Some(i) = chunk.iter().position(|&b| STRUCTURAL[b as usize]) else {
                if COPY {
                    out.extend_from_slice(chunk);
                }
                if !self.fill()? {
                    return Err(self.error("an object or array has no end"));
                }
                continue;
            };
            let b = chunk[i];
            let take = if b == b'"' { i } else { i + 1 };
            if COPY {
                out.extend_from_slice(&chunk[..take]);
            }
            self.pos += take;
            match b {
                b'"' => self.pass_string::<COPY>(out)?,
                b'{' | b'[' => depth += 1,
                _ => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(());
                    }
                }
            }
        }
    }

    fn pass_scalar<const COPY: bool>(&mut self, out: &mut Vec<u8>) -> Result<()> {
        loop {
            while self.pos < self.end {
                let b = self.buf[self.pos];
                if matches!(b, b',' | b'}' | b']' | b':' | b' ' | b'\n' | b'\r' | b'\t') {
                    return Ok(());
                }
                if COPY {
                    out.push(b);
                }
                self.pos += 1;
            }
            if !self.fill()? {
                return Ok(());
            }
        }
    }

    /// Consumes the next value if it is `null`.
    pub fn null(&mut self) -> Result<bool> {
        if self.kind()? != Kind::Null {
            return Ok(false);
        }
        self.scalar(|word| (word == "null").then_some(())).map(|()| true)
    }

    pub fn float(&mut self) -> Result<f64> {
        // Rust reads "NaN", "Infinity" and "-Infinity" as well as ordinary numbers.
        self.scalar(|word| word.parse().ok())
    }

    pub fn int(&mut self) -> Result<i64> {
        self.scalar(|word| {
            word.parse().ok().or_else(|| word.parse::<f64>().ok().filter(|f| f.fract() == 0.0 && f.abs() < 9e15).map(|f| f as i64))
        })
    }

    fn scalar<T>(&mut self, parse: impl FnOnce(&str) -> Option<T>) -> Result<T> {
        self.kind()?;
        let mut word = std::mem::take(&mut self.scratch);
        word.clear();
        self.pass_scalar::<true>(&mut word)?;
        let value = std::str::from_utf8(&word).ok().and_then(parse);
        let value = value.ok_or_else(|| self.error(&format!("unexpected value '{}'", word[..word.len().min(40)].escape_ascii())));
        self.scratch = word;
        value
    }

    /// Kind of the first key's value if that key is `name`, reading no further.
    pub fn first_value_kind(&mut self, name: &[u8]) -> Result<Option<Kind>> {
        self.expect(b'{')?;
        if self.peek()? != b'"' {
            return Ok(None);
        }
        let mut key = Vec::new();
        self.string(&mut key)?;
        self.expect(b':')?;
        if key == name { self.kind().map(Some) } else { Ok(None) }
    }

    /// Checks that nothing but whitespace is left. Reading to the end also checks the CRC.
    pub fn finish(&mut self) -> Result<()> {
        match self.peek_or_end()? {
            None => Ok(()),
            Some(_) => Err(self.error("extra data after the JSON value")),
        }
    }
}

fn push_char(out: &mut Vec<u8>, code: u32) {
    let c = char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER);
    out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `check` with every small buffer size, so each token gets split at each point.
    fn every_split(text: &str, check: impl Fn(&mut Json<&[u8]>)) {
        for size in 1..=text.len() + 1 {
            check(&mut Json::with_buffer(text.as_bytes(), size));
        }
    }

    fn json(text: &[u8]) -> Json<&[u8]> {
        Json::with_buffer(text, 4096)
    }

    fn decoded(text: &str) -> String {
        let mut out = Vec::new();
        json(text.as_bytes()).string(&mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn strings_decode_across_any_buffer_split() {
        let text = r#""a\"b\\c\/\n\t\u00e9 \ud83d\ude00 é😀 end""#;
        every_split(text, |j| {
            let mut out = Vec::new();
            j.string(&mut out).unwrap();
            assert_eq!(std::str::from_utf8(&out).unwrap(), "a\"b\\c/\n\té 😀 é😀 end");
            j.finish().unwrap();
        });
    }

    #[test]
    fn broken_surrogates_become_replacement_characters() {
        assert_eq!(decoded(r#""\ud800""#), "\u{FFFD}");
        assert_eq!(decoded(r#""\ude00x""#), "\u{FFFD}x");
        assert_eq!(decoded(r#""\ud800\n""#), "\u{FFFD}\n");
        assert_eq!(decoded(r#""\ud800\u0041""#), "\u{FFFD}A");
        assert_eq!(decoded(r#""\ud800\ud83d\ude00""#), "\u{FFFD}😀");
    }

    #[test]
    fn skip_and_raw_stop_at_the_same_place() {
        let value = r#"{"a": [1, {"b": "]}\"\\"}, NaN], "c": "x\\"}"#;
        let text = format!("[{value} , 7]");
        every_split(&text, |j| {
            let mut n = 0;
            j.array(|j| {
                n += 1;
                if n == 1 { j.skip() } else { j.int().map(|v| assert_eq!(v, 7)) }
            })
            .unwrap();
            assert_eq!(n, 2);
        });
        every_split(value, |j| {
            let mut out = Vec::new();
            j.raw(&mut out).unwrap();
            assert_eq!(std::str::from_utf8(&out).unwrap(), value);
        });
    }

    #[test]
    fn numbers_include_the_constants_inspect_writes() {
        assert!(json(&b"NaN"[..]).float().unwrap().is_nan());
        assert_eq!(json(&b"-Infinity"[..]).float().unwrap(), f64::NEG_INFINITY);
        assert_eq!(json(&b"12.0"[..]).int().unwrap(), 12);
        assert!(json(&b"12.5"[..]).int().is_err());
        assert!(json(&b"nope"[..]).null().is_err());
    }

    #[test]
    fn deep_nesting_does_not_overflow_the_stack() {
        let text = "[".repeat(2_000_000) + &"]".repeat(2_000_000);
        json(text.as_bytes()).skip().unwrap();
    }

    #[test]
    fn cut_off_input_is_an_error_at_every_length() {
        let text = r#"{"a": [1, "b\n", {"c": null}], "d": 2.5}"#;
        for n in 0..text.len() {
            let mut j = json(&text.as_bytes()[..n]);
            assert!(j.object(|j, _| j.skip()).is_err(), "accepted {:?}", &text[..n]);
        }
    }
}
