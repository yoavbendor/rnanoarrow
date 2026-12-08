// Licensed under the Apache License, Version 2.0.

//! # `rnanoarrow`
//!
//! Tiny, zero-dependency, 100% stable-Rust implementation of the Apache Arrow physical memory
//! layout, C Data & Stream Interface (`ArrowSchema`, `ArrowArray`, `ArrowArrayStream`), and
//! zero-copy Arrow IPC Stream reader/writer (`.arrows`), modeled on Apache C `nanoarrow`.
//!
//! Little-endian hosts only: buffers are written to IPC as raw native bytes and the reader
//! rejects big-endian streams, so a big-endian build is refused at compile time.

#[cfg(target_endian = "big")]
compile_error!("rnanoarrow supports little-endian targets only");

pub mod buffer;
pub mod chunked;
pub mod ffi;
pub mod ipc;
#[cfg(feature = "parquet")]
pub mod parquet;
pub mod schema;

pub use chunked::{spawn_sink, BatchSink, ChunkedTable, ChunkedWriter, ThreadSink};
pub use buffer::{bitmap_get, ArrowPrimitive, BitmapBuilder, Buffer64, Vec64, ARROW_ALIGNMENT};
pub use ffi::{
    export_array_stream, export_column, export_field, export_record_batch, export_schema,
    import_array_stream, import_column, import_field, import_record_batch,
    import_record_batch_with_schema, import_schema, ArrowArray, ArrowArrayStream, ArrowSchema,
    ARROW_FLAG_DICTIONARY_ORDERED, ARROW_FLAG_MAP_KEYS_SORTED, ARROW_FLAG_NULLABLE,
};
pub use ipc::{read_ipc_stream, read_ipc_stream_zero_copy, write_ipc_stream, IpcStreamWriter};
pub use schema::{Column, DataType, Field, RecordBatch, Schema, Utf8Builder};
