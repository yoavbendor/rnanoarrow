// Licensed under the Apache License, Version 2.0.

//! Chunked row-oriented writing: fill Arrow columns one row at a time, freeze every full chunk
//! into a [`RecordBatch`] with zero copy, and hand it to a [`BatchSink`].
//!
//! Memory use is bounded by one chunk plus the batches a sink still holds, so a run of millions
//! of rows never has to fit in RAM. The per-row path does not allocate: values are appended to
//! 64-byte aligned buffers that were sized when the chunk started.

use std::any::TypeId;
use std::io::{self, Write};
use std::mem;
use std::slice;
use std::sync::mpsc::{sync_channel, SyncSender};
use std::thread::JoinHandle;

use crate::buffer::{ArrowPrimitive, BitmapBuilder, Vec64};
use crate::ipc::IpcStreamWriter;
use crate::schema::{Column, DataType, RecordBatch, Schema};

// Batches and columns cross threads in `ThreadSink`.
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<RecordBatch>();
    assert_send::<Column>();
};

/// Destination for completed batches.
pub trait BatchSink {
    fn write_batch(&mut self, batch: &RecordBatch) -> io::Result<()>;
    /// Flush/close. Called once at the end; further writes are errors.
    fn finish(&mut self) -> io::Result<()>;
}

impl<W: Write> BatchSink for IpcStreamWriter<W> {
    fn write_batch(&mut self, batch: &RecordBatch) -> io::Result<()> {
        IpcStreamWriter::write_batch(self, batch)
    }

    fn finish(&mut self) -> io::Result<()> {
        self.finish_in_place()
    }
}

/// Collects clones of the batches (each clone shares the column buffers, so it is `O(1)` in
/// the data size).
impl BatchSink for Vec<RecordBatch> {
    fn write_batch(&mut self, batch: &RecordBatch) -> io::Result<()> {
        self.push(batch.clone());
        Ok(())
    }

    fn finish(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// Fixed-width bytes: primitives, `FixedSizeBinary`, and dictionary indices.
    Fixed,
    /// Bit-packed `Bool`.
    Bool,
    /// `i32` offsets plus variable-width bytes: `Utf8` and `Binary`.
    VarBin,
}

/// Builder state for one column of the current chunk.
struct ColBuilder {
    data_type: DataType,
    nullable: bool,
    layout: Layout,
    /// Element width in bytes for `Fixed` (0 otherwise).
    width: usize,
    /// `Fixed`: value bytes. `VarBin`: payload bytes.
    values: Vec64<u8>,
    /// `VarBin` only: offsets, starting with 0.
    offsets: Vec64<i32>,
    /// `Bool` only: value bits.
    bits: BitmapBuilder,
    /// Dictionary values (`Dictionary` columns only), shared by every chunk.
    dictionary: Option<Column>,
    /// Validity, created on the first null in the chunk and backfilled with `true`.
    validity: Option<BitmapBuilder>,
    nulls: usize,
    /// Values pushed for the current row, plus earlier rows of the chunk (must equal `rows + 1`
    /// after a complete row).
    len: usize,
}

impl ColBuilder {
    fn new(
        data_type: DataType,
        nullable: bool,
        dictionary: Option<Column>,
        rows_per_chunk: usize,
    ) -> Self {
        let (layout, width) = match &data_type {
            DataType::Bool => (Layout::Bool, 0),
            DataType::Utf8 | DataType::Binary => (Layout::VarBin, 0),
            DataType::FixedSizeBinary(w) => (Layout::Fixed, *w as usize),
            DataType::Dictionary { index_type, .. } => {
                (Layout::Fixed, index_type.byte_width().unwrap_or(0))
            }
            other => (Layout::Fixed, other.byte_width().unwrap_or(0)),
        };
        let mut b = Self {
            data_type,
            nullable,
            layout,
            width,
            values: Vec64::new(),
            offsets: Vec64::new(),
            bits: BitmapBuilder::new(),
            dictionary,
            validity: None,
            nulls: 0,
            len: 0,
        };
        b.reserve_chunk(rows_per_chunk);
        b
    }

    /// Allocate the buffers for a fresh chunk of `rows_per_chunk` rows.
    fn reserve_chunk(&mut self, rows_per_chunk: usize) {
        match self.layout {
            Layout::Fixed => self.values = Vec64::with_capacity(rows_per_chunk * self.width),
            Layout::Bool => self.bits = BitmapBuilder::with_capacity(rows_per_chunk),
            Layout::VarBin => {
                self.offsets = Vec64::with_capacity(rows_per_chunk + 1);
                self.offsets.push(0);
                self.values = Vec64::with_capacity(rows_per_chunk * 8);
            }
        }
    }

    #[inline]
    fn push_valid(&mut self) {
        self.len += 1;
        if let Some(bm) = self.validity.as_mut() {
            bm.push(true);
        }
    }

    /// Record a null for the row at index `rows` (the chunk's current row count).
    #[inline]
    fn push_null(&mut self, rows: usize) {
        let bm = self.validity.get_or_insert_with(|| {
            let mut b = BitmapBuilder::with_capacity(rows + 1);
            for _ in 0..rows {
                b.push(true);
            }
            b
        });
        bm.push(false);
        self.nulls += 1;
        self.len += 1;
        match self.layout {
            Layout::Fixed => {
                for _ in 0..self.width {
                    self.values.push(0);
                }
            }
            Layout::Bool => self.bits.push(false),
            Layout::VarBin => {
                let last = *self.offsets.as_slice().last().unwrap_or(&0);
                self.offsets.push(last);
            }
        }
    }

    /// Freeze the first `rows` rows into a column and reset for the next chunk.
    fn freeze(&mut self, rows: usize, rows_per_chunk: usize) -> Column {
        let (values, offsets) = match self.layout {
            Layout::Fixed => {
                let next = Vec64::with_capacity(rows_per_chunk * self.width);
                (mem::replace(&mut self.values, next).into_buffer(), None)
            }
            Layout::Bool => {
                let next = BitmapBuilder::with_capacity(rows_per_chunk);
                let (buf, _) = mem::replace(&mut self.bits, next).finish();
                (buf, None)
            }
            Layout::VarBin => {
                let mut next_offsets = Vec64::with_capacity(rows_per_chunk + 1);
                next_offsets.push(0);
                let offs = mem::replace(&mut self.offsets, next_offsets).into_buffer();
                let next_data = Vec64::with_capacity(rows_per_chunk * 8);
                let data = mem::replace(&mut self.values, next_data).into_buffer();
                (data, Some(offs))
            }
        };
        let null_count = mem::take(&mut self.nulls);
        let bitmap = self.validity.take();
        let validity = if null_count > 0 {
            bitmap.map(|bm| bm.finish().0)
        } else {
            None
        };
        self.len = 0;
        Column {
            data_type: self.data_type.clone(),
            len: rows,
            null_count,
            validity,
            offsets,
            values,
            dictionary: self.dictionary.clone().map(Box::new),
        }
    }
}

/// True when `T` can be pushed into a column of type `dt` (its values or, for a dictionary
/// column, its indices).
fn accepts<T: 'static>(dt: &DataType) -> bool {
    let t = TypeId::of::<T>();
    let physical = match dt {
        DataType::Dictionary { index_type, .. } => index_type.as_ref(),
        other => other,
    };
    match physical {
        DataType::Int8 => t == TypeId::of::<i8>(),
        DataType::Int16 => t == TypeId::of::<i16>(),
        DataType::Int32 => t == TypeId::of::<i32>(),
        DataType::Int64 => t == TypeId::of::<i64>(),
        DataType::UInt8 => t == TypeId::of::<u8>(),
        DataType::UInt16 => t == TypeId::of::<u16>(),
        DataType::UInt32 => t == TypeId::of::<u32>(),
        DataType::UInt64 => t == TypeId::of::<u64>(),
        DataType::Float32 => t == TypeId::of::<f32>(),
        DataType::Float64 => t == TypeId::of::<f64>(),
        _ => false,
    }
}

/// Builds record batches of at most `rows_per_chunk` rows, one row at a time.
///
/// For each row, push exactly one value into every column (in any order), then call
/// [`ChunkedTable::end_row`]. When [`ChunkedTable::is_full`] is true, call
/// [`ChunkedTable::take_batch`] to freeze the chunk.
pub struct ChunkedTable {
    schema: Schema,
    rows_per_chunk: usize,
    cols: Vec<ColBuilder>,
    /// Completed rows in the current chunk.
    rows: usize,
}

impl ChunkedTable {
    /// Supported field types: `Int8`..`UInt64`, `Float32`, `Float64`, `Bool`, `Utf8`, `Binary`,
    /// `FixedSizeBinary`, and `Dictionary` with an integer index and `Utf8` or `Binary` values.
    /// Any other type returns `Err`.
    ///
    /// Each dictionary field needs its values in `dictionaries` as `(field index, Column)`.
    /// The column is shared (not copied) by every chunk.
    pub fn new(
        schema: Schema,
        rows_per_chunk: usize,
        dictionaries: Vec<(usize, Column)>,
    ) -> Result<Self, String> {
        if rows_per_chunk == 0 {
            return Err("rows_per_chunk must be greater than zero".into());
        }
        let mut dicts: Vec<Option<Column>> = vec![None; schema.fields.len()];
        for (idx, col) in dictionaries {
            let slot = dicts.get_mut(idx).ok_or_else(|| {
                format!(
                    "dictionary for field {idx}, but the schema has {} fields",
                    schema.fields.len()
                )
            })?;
            if slot.is_some() {
                return Err(format!("duplicate dictionary for field {idx}"));
            }
            *slot = Some(col);
        }

        let mut cols = Vec::with_capacity(schema.fields.len());
        for (i, (field, dict)) in schema.fields.iter().zip(dicts).enumerate() {
            let ctx = |msg: &str| format!("field {i} (`{}`): {msg}", field.name);
            let dictionary = match &field.data_type {
                DataType::Dictionary {
                    index_type,
                    value_type,
                    ..
                } => {
                    if !matches!(
                        index_type.as_ref(),
                        DataType::Int8
                            | DataType::Int16
                            | DataType::Int32
                            | DataType::Int64
                            | DataType::UInt8
                            | DataType::UInt16
                            | DataType::UInt32
                            | DataType::UInt64
                    ) {
                        return Err(ctx("dictionary index must be an integer type"));
                    }
                    if !matches!(value_type.as_ref(), DataType::Utf8 | DataType::Binary) {
                        return Err(ctx("dictionary values must be Utf8 or Binary"));
                    }
                    let dict = dict.ok_or_else(|| ctx("dictionary values were not provided"))?;
                    if dict.data_type != **value_type {
                        return Err(ctx(
                            "dictionary values have a different type than the field",
                        ));
                    }
                    dict.validate()
                        .map_err(|e| ctx(&format!("invalid dictionary: {e}")))?;
                    Some(dict)
                }
                DataType::Bool
                | DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Float32
                | DataType::Float64
                | DataType::Utf8
                | DataType::Binary
                | DataType::FixedSizeBinary(_) => {
                    if dict.is_some() {
                        return Err(ctx("dictionary given for a non-dictionary field"));
                    }
                    None
                }
                other => return Err(ctx(&format!("unsupported type {other:?}"))),
            };
            if let DataType::FixedSizeBinary(w) = &field.data_type {
                if *w < 0 {
                    return Err(ctx("negative FixedSizeBinary width"));
                }
            }
            cols.push(ColBuilder::new(
                field.data_type.clone(),
                field.nullable,
                dictionary,
                rows_per_chunk,
            ));
        }

        Ok(Self {
            schema,
            rows_per_chunk,
            cols,
            rows: 0,
        })
    }

    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// Rows in the current (unflushed) chunk.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// True when the current chunk holds `rows_per_chunk` rows.
    pub fn is_full(&self) -> bool {
        self.rows >= self.rows_per_chunk
    }

    /// Append a fixed-width value (or a dictionary index, whose width must match `T`) to `col`
    /// for the current row. Panics in debug builds on a type mismatch.
    #[inline]
    pub fn push<T: ArrowPrimitive>(&mut self, col: usize, v: T) {
        let rows = self.rows;
        let c = &mut self.cols[col];
        debug_assert!(
            c.layout == Layout::Fixed && accepts::<T>(&c.data_type),
            "push::<{}> into column {col} of type {:?}",
            std::any::type_name::<T>(),
            c.data_type
        );
        debug_assert_eq!(c.len, rows, "column {col} received two values for one row");
        // Checked in release too: a wrong width would silently shift every later row.
        assert_eq!(
            mem::size_of::<T>(),
            c.width,
            "push::<{}> into column {col} of type {:?}",
            std::any::type_name::<T>(),
            c.data_type
        );
        // SAFETY: `ArrowPrimitive` types are plain old data with no padding, so their bytes can be read.
        let bytes =
            unsafe { slice::from_raw_parts(&v as *const T as *const u8, mem::size_of::<T>()) };
        c.values.extend_from_slice(bytes);
        c.push_valid();
    }

    /// Append a null to `col` for the current row. The column must be nullable.
    #[inline]
    pub fn push_null(&mut self, col: usize) {
        let rows = self.rows;
        let c = &mut self.cols[col];
        debug_assert!(c.nullable, "null pushed into non-nullable column {col}");
        debug_assert_eq!(c.len, rows, "column {col} received two values for one row");
        c.push_null(rows);
    }

    /// Append a `Bool` value to `col` for the current row.
    #[inline]
    pub fn push_bool(&mut self, col: usize, v: bool) {
        let rows = self.rows;
        let c = &mut self.cols[col];
        debug_assert!(
            c.layout == Layout::Bool,
            "push_bool into column {col} of type {:?}",
            c.data_type
        );
        debug_assert_eq!(c.len, rows, "column {col} received two values for one row");
        c.bits.push(v);
        c.push_valid();
    }

    /// Append bytes to a `Utf8`, `Binary` or `FixedSizeBinary` column for the current row.
    /// For `Utf8` the bytes must be valid UTF-8 (checked in debug builds only).
    #[inline]
    pub fn push_bytes(&mut self, col: usize, v: &[u8]) {
        let rows = self.rows;
        let c = &mut self.cols[col];
        debug_assert_eq!(c.len, rows, "column {col} received two values for one row");
        match c.layout {
            Layout::VarBin => {
                debug_assert!(
                    c.data_type != DataType::Utf8 || std::str::from_utf8(v).is_ok(),
                    "invalid UTF-8 pushed into Utf8 column {col}"
                );
                c.values.extend_from_slice(v);
                let end = i32::try_from(c.values.len())
                    .expect("chunk exceeds 2 GiB of Utf8/Binary data; use smaller chunks");
                c.offsets.push(end);
                c.push_valid();
            }
            Layout::Fixed => {
                debug_assert_eq!(
                    v.len(),
                    c.width,
                    "FixedSizeBinary value has the wrong width"
                );
                debug_assert!(matches!(c.data_type, DataType::FixedSizeBinary(_)));
                c.values.extend_from_slice(v);
                c.push_valid();
            }
            Layout::Bool => debug_assert!(false, "push_bytes into Bool column {col}"),
        }
    }

    /// Append a string to a `Utf8` or `Binary` column for the current row.
    #[inline]
    pub fn push_str(&mut self, col: usize, v: &str) {
        self.push_bytes(col, v.as_bytes());
    }

    /// Complete the current row. Every column must have received exactly one value.
    #[inline]
    pub fn end_row(&mut self) {
        debug_assert!(
            self.cols.iter().all(|c| c.len == self.rows + 1),
            "end_row: a column did not receive exactly one value for this row"
        );
        self.rows += 1;
    }

    /// Freeze the current chunk into a validated [`RecordBatch`] without copying any data, and
    /// start a new empty chunk with the same capacity. Returns `None` if the chunk is empty.
    ///
    /// Validity bitmaps are omitted for columns with no nulls in the chunk. Dictionary columns
    /// share the same dictionary `Column` in every chunk.
    ///
    /// # Panics
    /// Panics if a dictionary index is out of range for its dictionary, or if a column was not
    /// given exactly one value per row (misuse; debug builds catch the second case earlier).
    pub fn take_batch(&mut self) -> Option<RecordBatch> {
        if self.rows == 0 {
            return None;
        }
        let rows = mem::take(&mut self.rows);
        let rpc = self.rows_per_chunk;
        let columns: Vec<Column> = self.cols.iter_mut().map(|c| c.freeze(rows, rpc)).collect();
        Some(RecordBatch::try_new(self.schema.clone(), columns).expect(
            "ChunkedTable: invalid batch (dictionary index out of range or ragged columns)",
        ))
    }

    /// Replace the dictionary of a `Dictionary` column for the chunks taken from now on.
    /// The current chunk must be empty (call [`ChunkedTable::take_batch`] first).
    pub fn set_dictionary(&mut self, col: usize, dictionary: Column) -> Result<(), String> {
        if self.rows != 0 {
            return Err(
                "set_dictionary: the current chunk is not empty; call take_batch first".into(),
            );
        }
        let c = self
            .cols
            .get_mut(col)
            .ok_or_else(|| format!("column {col} is out of range"))?;
        let DataType::Dictionary { value_type, .. } = &c.data_type else {
            return Err(format!("column {col} is not a dictionary column"));
        };
        if dictionary.data_type != **value_type {
            return Err(format!(
                "dictionary type {:?} does not match {:?}",
                dictionary.data_type, value_type
            ));
        }
        dictionary.validate()?;
        c.dictionary = Some(dictionary);
        Ok(())
    }
}

/// A [`ChunkedTable`] that writes each full chunk to a sink.
pub struct ChunkedWriter<S: BatchSink> {
    pub table: ChunkedTable,
    sink: S,
}

impl<S: BatchSink> ChunkedWriter<S> {
    pub fn new(table: ChunkedTable, sink: S) -> Self {
        Self { table, sink }
    }

    /// Complete the current row, and write the chunk to the sink if it is now full.
    #[inline]
    pub fn end_row(&mut self) -> io::Result<()> {
        self.table.end_row();
        if self.table.is_full() {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Some(batch) = self.table.take_batch() {
            self.sink.write_batch(&batch)?;
        }
        Ok(())
    }

    /// Write the partial chunk, finish the sink, and return it.
    pub fn finish(mut self) -> io::Result<S> {
        self.flush()?;
        self.sink.finish()?;
        Ok(self.sink)
    }
}

/// A sink running on its own thread, fed through a bounded channel. Create it with [`spawn_sink`].
///
/// [`BatchSink::write_batch`] sends a clone of the batch (`O(1)` in the data size). An error from
/// the thread is returned by a later `write_batch` or by `finish`. Dropping a `ThreadSink` without
/// finishing it closes the channel and waits for the thread, so the sink is not left running.
pub struct ThreadSink<S> {
    tx: Option<SyncSender<RecordBatch>>,
    handle: Option<JoinHandle<io::Result<S>>>,
    finished: Option<S>,
}

/// Run `sink` on its own thread. Up to `depth` batches may wait in the channel; the producer
/// blocks when it is full.
pub fn spawn_sink<S: BatchSink + Send + 'static>(sink: S, depth: usize) -> ThreadSink<S> {
    let (tx, rx) = sync_channel::<RecordBatch>(depth);
    let handle = std::thread::spawn(move || -> io::Result<S> {
        let mut sink = sink;
        for batch in rx {
            sink.write_batch(&batch)?;
        }
        sink.finish()?;
        Ok(sink)
    });
    ThreadSink {
        tx: Some(tx),
        handle: Some(handle),
        finished: None,
    }
}

fn broken(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::BrokenPipe, msg)
}

impl<S> ThreadSink<S> {
    /// Close the channel, wait for the thread, and store the sink (or its error).
    fn wait(&mut self) -> io::Result<S> {
        self.tx.take();
        let handle = self
            .handle
            .take()
            .ok_or_else(|| broken("background sink was already joined"))?;
        handle
            .join()
            .map_err(|_| io::Error::other("background sink thread panicked"))?
    }

    /// Finish the sink if needed and return it. Use this to get the sink back after a
    /// [`ChunkedWriter::finish`].
    pub fn join(mut self) -> io::Result<S> {
        match self.finished.take() {
            Some(sink) => Ok(sink),
            None => self.wait(),
        }
    }
}

impl<S: BatchSink + Send + 'static> BatchSink for ThreadSink<S> {
    fn write_batch(&mut self, batch: &RecordBatch) -> io::Result<()> {
        let Some(tx) = self.tx.as_ref() else {
            return Err(broken("background sink is finished"));
        };
        if tx.send(batch.clone()).is_err() {
            // The thread has stopped; its error is the one to report.
            return match self.wait() {
                Err(e) => Err(e),
                Ok(sink) => {
                    self.finished = Some(sink);
                    Err(broken("background sink stopped early"))
                }
            };
        }
        Ok(())
    }

    fn finish(&mut self) -> io::Result<()> {
        if self.finished.is_some() {
            return Ok(());
        }
        let sink = self.wait()?;
        self.finished = Some(sink);
        Ok(())
    }
}

impl<S> Drop for ThreadSink<S> {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
