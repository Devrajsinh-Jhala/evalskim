//! Reads Inspect AI `.eval` logs into Arrow tables without building an object per message.
//!
//! A log is a zip file with one JSON document per sample, often hundreds of times larger than the
//! part a question needs. This crate streams each document through a fixed buffer and writes the
//! wanted fields straight into columns, several samples at a time.

pub mod json;
mod sample;
mod scan;
mod table;
pub mod zip;

#[cfg(feature = "python")]
mod python;

pub use scan::{Scan, header};
pub use table::{Kind, Spec};

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Json {
        message: String,
        offset: u64,
    },
    Format(String),
    /// The caller asked for something that doesn't exist.
    Argument(String),
    Cancelled,
    /// Another error, with the file or member it happened in.
    In(String, Box<Error>),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    fn within(self, place: impl std::fmt::Display) -> Self {
        match self {
            Error::Cancelled | Error::Argument(_) => self,
            other => Error::In(place.to_string(), Box::new(other)),
        }
    }

    /// The error itself, without the places it passed through.
    pub fn root(&self) -> &Error {
        match self {
            Error::In(_, inner) => inner.root(),
            other => other,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Json { message, offset } => write!(f, "{message} (byte {offset})"),
            Error::Format(message) | Error::Argument(message) => write!(f, "{message}"),
            Error::Cancelled => write!(f, "cancelled"),
            Error::In(place, inner) => write!(f, "{place}: {inner}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<arrow_schema::ArrowError> for Error {
    fn from(e: arrow_schema::ArrowError) -> Self {
        Error::Format(e.to_string())
    }
}
