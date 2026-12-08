// Licensed under the Apache License, Version 2.0.

//! Parquet input and output (feature `parquet`). Writing goes through the bundled
//! `nanoarrow2parquet` ([`ParquetWriter`]); reading through the bundled `parquet2nanoarrow`
//! ([`ParquetReader`], one [`RecordBatch`] per row group).
//!
//! Each [`ParquetWriter::write_batch`] call writes one row group. The batch is handed to the C++
//! writer through the Arrow C Data Interface without copying (see [`crate::export_record_batch`]);
//! the writer encodes and compresses it during the call and keeps no reference afterwards, so the
//! batch's memory can be freed as soon as the call returns. The footer is written by
//! [`ParquetWriter::close`] (or on drop): a process that dies before that leaves an unreadable file,
//! which is inherent to Parquet.
//!
//! Supported columns: every type rnanoarrow has (ints, floats, bool, utf8/binary and their large
//! variants, fixed-size binary) and dictionary columns with string or binary values, which are
//! written as Parquet dictionary pages.

use std::ffi::{c_char, c_int, c_uint, CStr, CString};
use std::io;
use std::path::Path;
use std::ptr;

// Link zstd (built by zstd-sys) for the C++ writer; no Rust code calls it directly.
use zstd_sys as _;

use crate::ffi::{
    export_record_batch, import_schema, stream_err_msg, stream_next_batch, ArrowArray,
    ArrowArrayStream, ArrowSchema,
};
use crate::schema::{RecordBatch, Schema};

#[repr(C)]
struct N2PWriter {
    _private: [u8; 0],
}

extern "C" {
    fn n2p_writer_open(out: *mut *mut N2PWriter, path: *const c_char) -> c_int;
    fn n2p_writer_write_batch(
        w: *mut N2PWriter,
        schema: *const ArrowSchema,
        batch: *const ArrowArray,
    ) -> c_int;
    fn n2p_writer_close(w: *mut N2PWriter) -> c_int;
    fn n2p_writer_last_error(w: *const N2PWriter) -> *const c_char;
    fn n2p_writer_set_codec(w: *mut N2PWriter, codec: c_int) -> c_int;
    fn n2p_writer_set_encoding(w: *mut N2PWriter, encoding: c_int) -> c_int;
}

/// Page compression codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Codec {
    #[default]
    Zstd,
    Uncompressed,
}

/// Page encodings (see `nanoarrow2parquet.h`, `N2PEncoding`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Encoding {
    /// Strings: dictionary when smaller, else PLAIN; everything else PLAIN.
    #[default]
    Auto,
    Plain,
    /// DELTA_BINARY_PACKED integers, DELTA_BYTE_ARRAY strings: good for sorted timestamps.
    Delta,
    /// BYTE_STREAM_SPLIT floats: better zstd ratios for measurement data.
    ByteStreamSplit,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ParquetOptions {
    pub codec: Codec,
    pub encoding: Encoding,
}

/// Streaming Parquet writer: one row group per batch, footer on close.
pub struct ParquetWriter {
    w: *mut N2PWriter,
    schema: Schema,
    rows: u64,
}

// The C++ writer has no thread affinity; it is only ever used through `&mut self`.
unsafe impl Send for ParquetWriter {}

fn n2p_error(w: *const N2PWriter, rc: c_int, what: &str) -> io::Error {
    let msg = if w.is_null() {
        String::new()
    } else {
        let p = unsafe { n2p_writer_last_error(w) };
        if p.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    };
    let kind = match rc {
        1 | 2 => io::ErrorKind::InvalidInput, // N2P_INVALID_ARGUMENT, N2P_UNSUPPORTED_TYPE
        _ => io::ErrorKind::Other,
    };
    io::Error::new(
        kind,
        format!("nanoarrow2parquet {what} failed (code {rc}): {msg}"),
    )
}

fn path_cstring(path: &Path) -> io::Result<CString> {
    #[cfg(unix)]
    let bytes = {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().to_vec()
    };
    #[cfg(not(unix))]
    let bytes = path
        .to_str()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "non-UTF-8 path"))?
        .as_bytes()
        .to_vec();
    CString::new(bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))
}

impl ParquetWriter {
    /// Create (truncate) `path`. Every batch must have `schema`'s fields.
    pub fn create(
        path: impl AsRef<Path>,
        schema: &Schema,
        opts: ParquetOptions,
    ) -> io::Result<Self> {
        let cpath = path_cstring(path.as_ref())?;
        let mut w: *mut N2PWriter = std::ptr::null_mut();
        let rc = unsafe { n2p_writer_open(&mut w, cpath.as_ptr()) };
        if rc != 0 || w.is_null() {
            let err = n2p_error(w, rc, "open");
            if !w.is_null() {
                unsafe { n2p_writer_close(w) };
            }
            return Err(err);
        }
        let me = Self {
            w,
            schema: schema.clone(),
            rows: 0,
        };
        let codec = match opts.codec {
            Codec::Zstd => 0,
            Codec::Uncompressed => 1,
        };
        let encoding = match opts.encoding {
            Encoding::Auto => 0,
            Encoding::Plain => 1,
            Encoding::Delta => 2,
            Encoding::ByteStreamSplit => 3,
        };
        let rc = unsafe { n2p_writer_set_codec(me.w, codec) };
        if rc != 0 {
            return Err(n2p_error(me.w, rc, "set_codec"));
        }
        let rc = unsafe { n2p_writer_set_encoding(me.w, encoding) };
        if rc != 0 {
            return Err(n2p_error(me.w, rc, "set_encoding"));
        }
        Ok(me)
    }

    /// Rows written so far.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// Write `batch` as one row group. Empty batches are skipped. The batch is validated and must
    /// have the writer's schema (same fields); its buffers are read in place, not copied.
    pub fn write_batch(&mut self, batch: &RecordBatch) -> io::Result<()> {
        if self.w.is_null() {
            return Err(io::Error::other("Parquet writer already closed"));
        }
        if batch.schema.fields != self.schema.fields {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "batch schema does not match the Parquet writer's schema",
            ));
        }
        if batch.num_rows == 0 {
            return Ok(());
        }
        let (arr, sch) = export_record_batch(batch)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let rc = unsafe { n2p_writer_write_batch(self.w, &sch, &arr) };
        // `arr` / `sch` drop here: their release callbacks drop our references to the buffers.
        if rc != 0 {
            return Err(n2p_error(self.w, rc, "write_batch"));
        }
        self.rows += batch.num_rows as u64;
        Ok(())
    }

    /// Write the footer and close the file.
    pub fn close(mut self) -> io::Result<()> {
        self.close_in_place()
    }

    /// Like [`ParquetWriter::close`] for callers that only hold `&mut self` (later writes fail).
    pub fn close_in_place(&mut self) -> io::Result<()> {
        if self.w.is_null() {
            return Ok(());
        }
        let w = std::mem::replace(&mut self.w, std::ptr::null_mut());
        // n2p_writer_close frees the writer whatever it returns, so the error text must be read
        // before; it can only describe the failure through its return code here.
        let rc = unsafe { n2p_writer_close(w) };
        if rc != 0 {
            return Err(io::Error::other(format!(
                "nanoarrow2parquet close failed (code {rc})"
            )));
        }
        Ok(())
    }
}

/// `finish` closes the file (writes the footer).
impl crate::chunked::BatchSink for ParquetWriter {
    fn write_batch(&mut self, batch: &RecordBatch) -> io::Result<()> {
        ParquetWriter::write_batch(self, batch)
    }

    fn finish(&mut self) -> io::Result<()> {
        self.close_in_place()
    }
}

impl Drop for ParquetWriter {
    fn drop(&mut self) {
        let _ = self.close_in_place();
    }
}

// ---------------------------------------------------------------------------------------------
// Reader: bundled parquet2nanoarrow (C ABI `p2n_open_stream_ex`).
// ---------------------------------------------------------------------------------------------

extern "C" {
    fn p2n_open_stream_ex(
        path: *const c_char,
        columns: *const *const c_char,
        n_columns: c_int,
        skip_unsupported: c_int,
        threads: c_uint,
        out: *mut ArrowArrayStream,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
}

/// Size of the buffer p2n writes its error message into.
const P2N_ERR_LEN: usize = 512;

/// Reads a Parquet file one row group at a time. Each item is a [`RecordBatch`] of the file's
/// schema (one per row group, so a file with no row groups yields nothing).
///
/// Batch buffers are handed over from the C++ reader without copying, and a batch stays valid after
/// the reader is dropped. Dictionary-encoded string columns are read back as plain `Utf8` (the
/// dictionary is decoded by parquet2nanoarrow), so the schema has no `Dictionary` fields for them.
pub struct ParquetReader {
    stream: ArrowArrayStream,
    schema: Schema,
    done: bool,
}

// The C++ reader is only ever driven through `&mut self`.
unsafe impl Send for ParquetReader {}

impl ParquetReader {
    /// Open `path`. `columns` selects top-level columns by name (in the order given); `None` reads
    /// every column. A missing file is [`io::ErrorKind::NotFound`]; a file that is not valid
    /// Parquet, or an unknown or unsupported column, is [`io::ErrorKind::InvalidData`] carrying
    /// parquet2nanoarrow's message.
    pub fn open(path: impl AsRef<Path>, columns: Option<&[&str]>) -> io::Result<Self> {
        let path = path.as_ref();
        // Checked here so a missing file is NotFound (with the OS message) rather than a parse error.
        std::fs::metadata(path)?;
        let cpath = path_cstring(path)?;
        let names: Vec<CString> = columns
            .unwrap_or(&[])
            .iter()
            .map(|c| {
                CString::new(*c).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "column name contains NUL")
                })
            })
            .collect::<io::Result<_>>()?;
        if matches!(columns, Some(c) if c.is_empty()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty column projection",
            ));
        }
        let ptrs: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
        let (cols, n_cols) = match columns {
            Some(_) => (ptrs.as_ptr(), ptrs.len() as c_int),
            None => (ptr::null(), 0),
        };

        // The stream is owned from here on: its Drop calls the producer's release callback, even
        // when p2n_open_stream_ex fails part-way.
        let mut stream = ArrowArrayStream::empty();
        let mut err = [0 as c_char; P2N_ERR_LEN];
        let rc = unsafe {
            p2n_open_stream_ex(
                cpath.as_ptr(),
                cols,
                n_cols,
                0,
                1,
                &mut stream,
                err.as_mut_ptr(),
                P2N_ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("parquet2nanoarrow: {}", c_err_text(&err, rc)),
            ));
        }

        let get_schema = stream.get_schema.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "parquet2nanoarrow: null get_schema",
            )
        })?;
        let mut raw = ArrowSchema::empty();
        let rc = unsafe { get_schema(&mut stream, &mut raw) };
        if rc != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                stream_err_msg(&mut stream, rc, "get_schema"),
            ));
        }
        let schema = unsafe { import_schema(&raw) }
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(Self {
            stream,
            schema,
            done: false,
        })
    }

    /// The schema of the batches (the projected columns, in projection order).
    pub fn schema(&self) -> &Schema {
        &self.schema
    }
}

/// Text of p2n's error buffer (NUL-terminated within `err`), or the return code if it is empty.
fn c_err_text(err: &[c_char; P2N_ERR_LEN], rc: c_int) -> String {
    let bytes: &[u8] = unsafe { &*(err as *const [c_char] as *const [u8]) };
    match CStr::from_bytes_until_nul(bytes) {
        Ok(s) if !s.to_bytes().is_empty() => s.to_string_lossy().into_owned(),
        _ => format!("error code {rc}"),
    }
}

impl Iterator for ParquetReader {
    type Item = io::Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match unsafe { stream_next_batch(&mut self.stream, &self.schema) } {
            Ok(Some(batch)) => Some(Ok(batch)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(e) => {
                self.done = true;
                Some(Err(io::Error::new(io::ErrorKind::InvalidData, e)))
            }
        }
    }
}

/// Read a whole Parquet file: its schema and every row group as a batch (see [`ParquetReader`]).
pub fn read_parquet(
    path: impl AsRef<Path>,
    columns: Option<&[&str]>,
) -> io::Result<(Schema, Vec<RecordBatch>)> {
    let reader = ParquetReader::open(path, columns)?;
    let schema = reader.schema().clone();
    let batches = reader.collect::<io::Result<Vec<_>>>()?;
    Ok((schema, batches))
}
