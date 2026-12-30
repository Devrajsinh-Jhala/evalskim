//! The `evalskim._native` module. `python/evalskim/__init__.py` is the public face.

use std::path::PathBuf;

use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::{RecordBatch, RecordBatchIterator};
use arrow_schema::SchemaRef;
use arrow_schema::ffi::FFI_ArrowSchema;
use pyo3::exceptions::{PyKeyboardInterrupt, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyTuple};

use crate::{Error, Kind, Spec};

pyo3::create_exception!(evalskim, LogError, PyValueError, "The file is damaged, or is not a log evalskim can read.");

impl From<Error> for PyErr {
    fn from(error: Error) -> Self {
        let message = error.to_string();
        match error.root() {
            Error::Argument(_) => PyValueError::new_err(message),
            Error::Cancelled => PyKeyboardInterrupt::new_err(()),
            Error::Io(e) => match (e.kind(), e.raw_os_error()) {
                (std::io::ErrorKind::NotFound, _) => pyo3::exceptions::PyFileNotFoundError::new_err(message),
                (_, Some(_)) => PyOSError::new_err(message),
                _ => LogError::new_err(message),
            },
            _ => LogError::new_err(message),
        }
    }
}

/// Rows from one or more logs, held in Arrow memory.
#[pyclass(frozen, module = "evalskim._native")]
struct Batches {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
}

#[pymethods]
impl Batches {
    #[getter]
    fn num_rows(&self) -> usize {
        self.batches.iter().map(RecordBatch::num_rows).sum()
    }

    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.schema.fields().iter().map(|f| f.name().clone()).collect()
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.batches.iter().map(RecordBatch::get_array_memory_size).sum()
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(&self, py: Python<'py>, requested_schema: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyCapsule>> {
        // The Arrow protocol lets a producer ignore the schema a consumer would prefer.
        let _ = requested_schema;
        let batches = self.batches.clone().into_iter().map(Ok);
        let stream = FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, self.schema.clone())));
        PyCapsule::new_with_value(py, stream, c"arrow_array_stream")
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let schema = FFI_ArrowSchema::try_from(self.schema.as_ref()).map_err(Error::from)?;
        PyCapsule::new_with_value(py, schema, c"arrow_schema")
    }
}

#[pyclass(frozen, module = "evalskim._native")]
struct Scan(crate::Scan);

#[pymethods]
impl Scan {
    #[new]
    fn new(py: Python<'_>, files: Vec<PathBuf>) -> PyResult<Self> {
        Ok(Self(py.detach(|| crate::Scan::new(files))?))
    }

    #[getter]
    fn units(&self) -> usize {
        self.0.units()
    }

    #[getter]
    fn samples(&self) -> usize {
        self.0.samples()
    }

    /// `tables` is a list of (table name, column names or None).
    fn read<'py>(
        &self,
        py: Python<'py>,
        tables: Vec<(String, Option<Vec<String>>)>,
        start: usize,
        stop: usize,
        threads: usize,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let mut specs = Vec::new();
        for (name, columns) in &tables {
            let kind = Kind::parse(name).ok_or_else(|| PyValueError::new_err(format!("no table '{name}'")))?;
            specs.push(Spec::new(kind, columns.as_deref())?);
        }
        let mut signal = None;
        let result = py.detach(|| {
            self.0.read(&specs, start, stop, threads, || {
                signal = Python::attach(|py| py.check_signals()).err();
                signal.is_none()
            })
        });
        if let Some(signal) = signal {
            return Err(signal);
        }
        let tables = result?.into_iter().zip(&specs).map(|(batches, spec)| Batches { schema: spec.schema(), batches });
        PyTuple::new(py, tables.map(|t| Py::new(py, t)).collect::<PyResult<Vec<_>>>()?)
    }
}

#[pyfunction]
fn header(py: Python<'_>, path: PathBuf) -> PyResult<Vec<u8>> {
    Ok(py.detach(|| crate::header(&path))?)
}

#[pyfunction]
fn column_names(table: &str) -> PyResult<Vec<&'static str>> {
    let kind = Kind::parse(table).ok_or_else(|| PyValueError::new_err(format!("no table '{table}'")))?;
    Ok(kind.column_names().collect())
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("LogError", module.py().get_type::<LogError>())?;
    module.add_class::<Batches>()?;
    module.add_class::<Scan>()?;
    module.add_function(wrap_pyfunction!(header, module)?)?;
    module.add_function(wrap_pyfunction!(column_names, module)?)
}
