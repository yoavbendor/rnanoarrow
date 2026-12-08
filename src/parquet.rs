// Licensed under the Apache License, Version 2.0.

//! Chunked Parquet output through the bundled `nanoarrow2parquet` writer (feature `parquet`).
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

use std::ffi::{c_char, c_int, CStr, CString};
use std::io;
use std::path::Path;

// Link zstd (built by zstd-sys) for the C++ writer; no Rust code calls it directly.
use zstd_sys as _;

use crate::ffi::{export_record_batch, ArrowArray, ArrowSchema};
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
