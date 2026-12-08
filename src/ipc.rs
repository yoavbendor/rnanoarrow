// Licensed under the Apache License, Version 2.0.

//! Zero-dependency Apache Arrow IPC Stream encoder and zero-copy decoder (`.arrows`).
//!
//! Produces and consumes standard Arrow IPC encapsulated stream messages (`0xFFFFFFFF` continuation
//! + 32-bit metadata length + FlatBuffer `Message` + 64-byte padded body buffers), byte-compatible
//! with Apache C `nanoarrow_ipc`, `pyarrow.ipc`, and `nanolance`'s `arrowipc2lance`.

use std::collections::HashMap;
use std::io::{self, Write};

use crate::buffer::Buffer64;
use crate::schema::{Column, DataType, Field, RecordBatch, Schema};

const CONTINUATION_MARKER: i32 = -1; // 0xFFFF_FFFF
const METADATA_VERSION_V4: i16 = 3;
const METADATA_VERSION_V5: i16 = 4;

const MSG_HEADER_SCHEMA: u8 = 1;
const MSG_HEADER_DICTIONARY_BATCH: u8 = 2;
const MSG_HEADER_RECORD_BATCH: u8 = 3;

const FB_TYPE_NULL: u8 = 1;
const FB_TYPE_INT: u8 = 2;
const FB_TYPE_FLOATING_POINT: u8 = 3;
const FB_TYPE_BINARY: u8 = 4;
const FB_TYPE_UTF8: u8 = 5;
const FB_TYPE_BOOL: u8 = 6;
const FB_TYPE_FIXED_SIZE_BINARY: u8 = 15;
const FB_TYPE_LARGE_BINARY: u8 = 19;
const FB_TYPE_LARGE_UTF8: u8 = 20;

const PRECISION_SINGLE: i16 = 1;
const PRECISION_DOUBLE: i16 = 2;

// -----------------------------------------------------------------------------
// Tiny Backwards FlatBuffer Builder (~110 LOC, zero external crates)
// -----------------------------------------------------------------------------

struct FbBuilder {
    /// Buffer grows backwards from the end so all relative `uoffset_t`s are positive.
    buf: Vec<u8>,
    head: usize,
    min_align: usize,
}

/// Offset measured from the *end* of `buf` (`pos_from_end = buf.len() - pos`).
#[derive(Clone, Copy)]
struct FbOff(u32);

impl FbBuilder {
    fn with_capacity(cap: usize) -> Self {
        let cap = cap.max(256);
        Self {
            buf: vec![0u8; cap],
            head: cap,
            min_align: 4,
        }
    }

    fn cur_off(&self) -> u32 {
        (self.buf.len() - self.head) as u32
    }

    fn ensure(&mut self, needed: usize) {
        if self.head >= needed {
            return;
        }
        let old_len = self.buf.len();
        let used = old_len - self.head;
        let new_len = (old_len * 2).max(used + needed + 128);
        let mut new_buf = vec![0u8; new_len];
        let new_head = new_len - used;
        new_buf[new_head..].copy_from_slice(&self.buf[self.head..]);
        self.buf = new_buf;
        self.head = new_head;
    }

    fn align(&mut self, size: usize, additional_bytes: usize) {
        if size > self.min_align {
            self.min_align = size;
        }
        let cur_used = self.buf.len() - self.head + additional_bytes;
        let pad = (size - (cur_used & (size - 1))) & (size - 1);
        if pad > 0 {
            self.ensure(pad);
            for i in 0..pad {
                self.buf[self.head - 1 - i] = 0;
            }
            self.head -= pad;
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        self.ensure(bytes.len());
        self.head -= bytes.len();
        self.buf[self.head..self.head + bytes.len()].copy_from_slice(bytes);
    }

    fn push_u8(&mut self, v: u8) {
        self.ensure(1);
        self.head -= 1;
        self.buf[self.head] = v;
    }

    fn push_u16(&mut self, v: u16) {
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_u32(&mut self, v: u32) {
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_i32(&mut self, v: i32) {
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_i64(&mut self, v: i64) {
        self.push_bytes(&v.to_le_bytes());
    }

    fn create_string(&mut self, s: &str) -> FbOff {
        self.align(4, s.len() + 1 + 4);
        self.push_u8(0); // trailing NUL
        self.push_bytes(s.as_bytes());
        self.push_u32(s.len() as u32);
        FbOff(self.cur_off())
    }

    fn create_offset_vector(&mut self, items: &[FbOff]) -> FbOff {
        self.align(4, items.len() * 4 + 4);
        for &item in items.iter().rev() {
            self.ensure(4);
            // At the slot we're about to write (`head - 4`), `slot_off_from_end = cur_off() + 4`.
            let slot_off = self.cur_off() + 4;
            let rel = slot_off - item.0;
            self.push_u32(rel);
        }
        self.push_u32(items.len() as u32);
        FbOff(self.cur_off())
    }

    /// Vector of 16-byte `(i64, i64)` structs (`FieldNode` or `Buffer`).
    /// In FlatBuffers, the 8-byte-aligned struct payload starts immediately *after* the 4-byte `u32` length prefix.
    fn create_i64_pair_vector(&mut self, pairs: &[(i64, i64)]) -> FbOff {
        self.align(8, pairs.len() * 16);
        for &(a, b) in pairs.iter().rev() {
            self.push_i64(b);
            self.push_i64(a);
        }
        self.push_u32(pairs.len() as u32);
        FbOff(self.cur_off())
    }

    /// Encode a table given `(slot_index, alignment, field_kind)` entries.
    fn build_table(&mut self, num_slots: usize, fields: &[(usize, FbVal)]) -> FbOff {
        // Align table payload to max field alignment (at least 4 for vtable soffset_t).
        let mut max_f_align = 4usize;
        for (_, v) in fields {
            max_f_align = max_f_align.max(v.align());
        }
        let mut slots = vec![0u16; num_slots];

        // Reserve temporary byte buffer for table data (excluding leading 4-byte soffset_t).
        let mut tdata: Vec<u8> = Vec::with_capacity(fields.len() * 8);
        // Tracks offset fields inside `tdata`: `(pos_in_tdata, target_FbOff)`.
        let mut patches: Vec<(usize, FbOff)> = Vec::new();

        // Place widest fields first to avoid waste.
        let mut ordered: Vec<(usize, FbVal)> = fields.to_vec();
        ordered.sort_by(|a, b| b.1.align().cmp(&a.1.align()).then(a.0.cmp(&b.0)));

        for (slot, val) in ordered {
            let al = val.align();
            while (4 + tdata.len()) % al != 0 {
                tdata.push(0);
            }
            // Offset relative to start of table (where 4-byte soffset_t sits at offset 0).
            slots[slot] = (4 + tdata.len()) as u16;
            match val {
                FbVal::U8(x) => tdata.push(x),
                FbVal::I16(x) => tdata.extend_from_slice(&x.to_le_bytes()),
                FbVal::I32(x) => tdata.extend_from_slice(&x.to_le_bytes()),
                FbVal::I64(x) => tdata.extend_from_slice(&x.to_le_bytes()),
                FbVal::Ref(target) => {
                    let pos = tdata.len();
                    tdata.extend_from_slice(&0u32.to_le_bytes());
                    patches.push((pos, target));
                }
            }
        }
        while (4 + tdata.len()) % 4 != 0 {
            tdata.push(0);
        }
        let table_size = 4 + tdata.len();
        self.align(max_f_align, table_size);
        self.push_bytes(&tdata);
        // Reserve 4 bytes for soffset_t to vtable (filled once vtable is written).
        self.push_i32(0);
        let table_start_head = self.head;
        let table_off_from_end = self.cur_off();

        // Patch all uoffset_t fields inside the table now that we know its exact position.
        let total_len = self.buf.len();
        for (pos_in_tdata, target) in patches {
            let field_head = table_start_head + 4 + pos_in_tdata;
            let field_off_from_end = (total_len - field_head) as u32;
            let rel = field_off_from_end - target.0;
            self.buf[field_head..field_head + 4].copy_from_slice(&rel.to_le_bytes());
        }

        // Trim trailing unused vtable slots.
        let mut active_slots = num_slots;
        while active_slots > 0 && slots[active_slots - 1] == 0 {
            active_slots -= 1;
        }
        let vtable_bytes = (2 + active_slots) * 2;
        self.align(2, vtable_bytes);
        for &s in slots[..active_slots].iter().rev() {
            self.push_u16(s);
        }
        self.push_u16(table_size as u16);
        self.push_u16(vtable_bytes as u16);
        let vtable_off_from_end = self.cur_off();

        // Write `soffset_t = table_start - vtable_start = vtable_off_from_end - table_off_from_end`
        // (positive because vtable sits at a lower memory address than table!).
        let soffset = (vtable_off_from_end as i32) - (table_off_from_end as i32);
        let table_head = self.buf.len() - table_off_from_end as usize;
        self.buf[table_head..table_head + 4].copy_from_slice(&soffset.to_le_bytes());

        FbOff(table_off_from_end)
    }

    fn finish(&mut self, root: FbOff) -> Vec<u8> {
        self.align(self.min_align, 4);
        let root_slot_off = self.cur_off() + 4;
        let rel = root_slot_off - root.0;
        self.push_u32(rel);
        self.buf[self.head..].to_vec()
    }
}

#[derive(Clone, Copy)]
enum FbVal {
    U8(u8),
    I16(i16),
    I32(i32),
    I64(i64),
    Ref(FbOff),
}

impl FbVal {
    fn align(self) -> usize {
        match self {
            FbVal::U8(_) => 1,
            FbVal::I16(_) => 2,
            FbVal::I32(_) | FbVal::Ref(_) => 4,
            FbVal::I64(_) => 8,
        }
    }
}

// -----------------------------------------------------------------------------
// Arrow IPC Stream Writer
// -----------------------------------------------------------------------------

fn pad64(len: usize) -> usize {
    (64 - (len & 63)) & 63
}

fn encode_kv_vec(fb: &mut FbBuilder, pairs: &[(String, String)]) -> Option<FbOff> {
    if pairs.is_empty() {
        return None;
    }
    let mut kv_offs = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        let ko = fb.create_string(k);
        let vo = fb.create_string(v);
        let t = fb.build_table(2, &[(0, FbVal::Ref(ko)), (1, FbVal::Ref(vo))]);
        kv_offs.push(t);
    }
    Some(fb.create_offset_vector(&kv_offs))
}

fn encode_type_table(fb: &mut FbBuilder, dt: &DataType) -> (u8, FbOff) {
    match dt {
        DataType::Null => (FB_TYPE_NULL, fb.build_table(0, &[])),
        DataType::Bool => (FB_TYPE_BOOL, fb.build_table(0, &[])),
        DataType::Int8 => (FB_TYPE_INT, fb.build_table(2, &[(0, FbVal::I32(8)), (1, FbVal::U8(1))])),
        DataType::UInt8 => (FB_TYPE_INT, fb.build_table(2, &[(0, FbVal::I32(8))])),
        DataType::Int16 => (FB_TYPE_INT, fb.build_table(2, &[(0, FbVal::I32(16)), (1, FbVal::U8(1))])),
        DataType::UInt16 => (FB_TYPE_INT, fb.build_table(2, &[(0, FbVal::I32(16))])),
        DataType::Int32 => (FB_TYPE_INT, fb.build_table(2, &[(0, FbVal::I32(32)), (1, FbVal::U8(1))])),
        DataType::UInt32 => (FB_TYPE_INT, fb.build_table(2, &[(0, FbVal::I32(32))])),
        DataType::Int64 => (FB_TYPE_INT, fb.build_table(2, &[(0, FbVal::I32(64)), (1, FbVal::U8(1))])),
        DataType::UInt64 => (FB_TYPE_INT, fb.build_table(2, &[(0, FbVal::I32(64))])),
        DataType::Float32 => (
            FB_TYPE_FLOATING_POINT,
            fb.build_table(1, &[(0, FbVal::I16(PRECISION_SINGLE))]),
        ),
        DataType::Float64 => (
            FB_TYPE_FLOATING_POINT,
            fb.build_table(1, &[(0, FbVal::I16(PRECISION_DOUBLE))]),
        ),
        DataType::Utf8 => (FB_TYPE_UTF8, fb.build_table(0, &[])),
        DataType::LargeUtf8 => (FB_TYPE_LARGE_UTF8, fb.build_table(0, &[])),
        DataType::Binary => (FB_TYPE_BINARY, fb.build_table(0, &[])),
        DataType::LargeBinary => (FB_TYPE_LARGE_BINARY, fb.build_table(0, &[])),
        DataType::FixedSizeBinary(w) => (
            FB_TYPE_FIXED_SIZE_BINARY,
            fb.build_table(1, &[(0, FbVal::I32(*w))]),
        ),
        DataType::Dictionary { value_type, .. } => encode_type_table(fb, value_type),
    }
}

fn encode_field(fb: &mut FbBuilder, field: &Field, dict_id: Option<i64>) -> FbOff {
    let name_off = fb.create_string(&field.name);
    let (ty_tag, ty_off) = encode_type_table(fb, &field.data_type);
    let empty_children = fb.create_offset_vector(&[]);
    let kv_off = encode_kv_vec(fb, &field.metadata);

    let dict_off = match (&field.data_type, dict_id) {
        (
            DataType::Dictionary {
                index_type,
                ordered,
                ..
            },
            Some(id),
        ) => {
            let (_, idx_tbl) = encode_type_table(fb, index_type);
            let mut df = vec![(0, FbVal::I64(id)), (1, FbVal::Ref(idx_tbl))];
            if *ordered {
                df.push((2, FbVal::U8(1)));
            }
            Some(fb.build_table(4, &df))
        }
        _ => None,
    };

    // Field slots: 0=name, 1=nullable, 2=type_type (u8), 3=type (offset), 4=dictionary, 5=children, 6=custom_metadata
    let mut f = vec![
        (0, FbVal::Ref(name_off)),
        (2, FbVal::U8(ty_tag)),
        (3, FbVal::Ref(ty_off)),
        (5, FbVal::Ref(empty_children)),
    ];
    if field.nullable {
        f.push((1, FbVal::U8(1)));
    }
    if let Some(d) = dict_off {
        f.push((4, FbVal::Ref(d)));
    }
    if let Some(kv) = kv_off {
        f.push((6, FbVal::Ref(kv)));
    }
    fb.build_table(7, &f)
}

fn write_encapsulated_message<W: Write>(
    w: &mut W,
    fb_bytes: &[u8],
    body_slices: &[&[u8]],
) -> io::Result<()> {
    const ZEROS_64: [u8; 64] = [0u8; 64];
    // Pad (8-byte prefix + FlatBuffer) to a 64-byte multiple: `meta_size` stays 8-byte aligned
    // per Arrow IPC spec AND every body buffer starts on an exact 64-byte SIMD boundary!
    let pad = pad64(8 + fb_bytes.len());
    let meta_size = (fb_bytes.len() + pad) as i32;
    w.write_all(&CONTINUATION_MARKER.to_le_bytes())?;
    w.write_all(&meta_size.to_le_bytes())?;
    w.write_all(fb_bytes)?;
    if pad > 0 {
        w.write_all(&ZEROS_64[..pad])?;
    }
    for sl in body_slices {
        if !sl.is_empty() {
            w.write_all(sl)?;
            let bpad = pad64(sl.len());
            if bpad > 0 {
                w.write_all(&ZEROS_64[..bpad])?;
            }
        }
    }
    Ok(())
}

fn collect_column_buffers<'a>(
    col: &'a Column,
    nodes: &mut Vec<(i64, i64)>,
    buffers: &mut Vec<(i64, i64)>,
    slices: &mut Vec<&'a [u8]>,
    offset: &mut usize,
) {
    nodes.push((col.len as i64, col.null_count as i64));
    let mut push_buf = |opt_bytes: Option<&'a [u8]>| {
        match opt_bytes {
            Some(b) if !b.is_empty() => {
                buffers.push((*offset as i64, b.len() as i64));
                slices.push(b);
                *offset += b.len() + pad64(b.len());
            }
            _ => {
                buffers.push((*offset as i64, 0));
            }
        }
    };

    match &col.data_type {
        DataType::Null => {}
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {
            let val_sl = if col.null_count > 0 {
                col.validity.as_ref().map(|b| b.as_bytes())
            } else {
                None
            };
            push_buf(val_sl);
            push_buf(col.offsets.as_ref().map(|b| b.as_bytes()));
            push_buf(Some(col.values.as_bytes()));
        }
        _ => {
            let val_sl = if col.null_count > 0 {
                col.validity.as_ref().map(|b| b.as_bytes())
            } else {
                None
            };
            push_buf(val_sl);
            push_buf(Some(col.values.as_bytes()));
        }
    }
}

fn encode_record_batch_table(
    fb: &mut FbBuilder,
    num_rows: usize,
    nodes: &[(i64, i64)],
    buffers: &[(i64, i64)],
) -> FbOff {
    let nodes_off = fb.create_i64_pair_vector(nodes);
    let bufs_off = fb.create_i64_pair_vector(buffers);
    let mut fields = vec![(1, FbVal::Ref(nodes_off)), (2, FbVal::Ref(bufs_off))];
    if num_rows > 0 {
        fields.push((0, FbVal::I64(num_rows as i64)));
    }
    fb.build_table(3, &fields)
}

fn encode_message(fb: &mut FbBuilder, header_type: u8, header_off: FbOff, body_len: usize) -> Vec<u8> {
    // Message slots: 0=version (i16), 1=header_type (u8), 2=header (offset), 3=bodyLength (i64)
    let mut fields = vec![
        (0, FbVal::I16(METADATA_VERSION_V5)),
        (1, FbVal::U8(header_type)),
        (2, FbVal::Ref(header_off)),
    ];
    if body_len > 0 {
        fields.push((3, FbVal::I64(body_len as i64)));
    }
    let root = fb.build_table(5, &fields);
    fb.finish(root)
}

fn invalid_input(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

/// Streaming writer for standard Apache Arrow IPC Streams (`.arrows`).
///
/// Every batch must have the writer's schema (same fields) and pass [`RecordBatch::validate`].
/// A dictionary is written before the first batch that uses it; when a later batch carries a
/// different dictionary for the same field, a replacement `DictionaryBatch` (`isDelta = false`)
/// is written before that batch, as the IPC streaming format allows.
pub struct IpcStreamWriter<W: Write> {
    writer: W,
    schema: Schema,
    dict_ids: Vec<Option<i64>>,
    /// Last dictionary written for each field (`None` until first written / for non-dictionary fields).
    last_dicts: Vec<Option<Column>>,
    finished: bool,
}

impl<W: Write> IpcStreamWriter<W> {
    pub fn try_new(mut writer: W, schema: &Schema) -> io::Result<Self> {
        let mut dict_ids = Vec::with_capacity(schema.fields.len());
        let mut next_id = 0i64;
        for f in &schema.fields {
            if matches!(f.data_type, DataType::Dictionary { .. }) {
                dict_ids.push(Some(next_id));
                next_id += 1;
            } else {
                dict_ids.push(None);
            }
        }

        let mut fb = FbBuilder::with_capacity(512);
        let mut field_offs = Vec::with_capacity(schema.fields.len());
        for (f, did) in schema.fields.iter().zip(dict_ids.iter()) {
            field_offs.push(encode_field(&mut fb, f, *did));
        }
        let fields_vec = fb.create_offset_vector(&field_offs);
        let kv_vec = encode_kv_vec(&mut fb, &schema.metadata);
        // Schema slots: 0=endianness (0=Little, default), 1=fields, 2=custom_metadata
        let mut sfields = vec![(1, FbVal::Ref(fields_vec))];
        if let Some(kv) = kv_vec {
            sfields.push((2, FbVal::Ref(kv)));
        }
        let schema_off = fb.build_table(4, &sfields);
        let msg_bytes = encode_message(&mut fb, MSG_HEADER_SCHEMA, schema_off, 0);
        write_encapsulated_message(&mut writer, &msg_bytes, &[])?;

        let last_dicts = vec![None; schema.fields.len()];
        Ok(Self {
            writer,
            schema: schema.clone(),
            dict_ids,
            last_dicts,
            finished: false,
        })
    }

    /// Write one batch (preceded by any dictionary it introduces or replaces).
    ///
    /// Fails with `InvalidInput`, writing nothing, if the batch's fields differ from the writer's
    /// schema or a column fails [`Column::validate`].
    pub fn write_batch(&mut self, batch: &RecordBatch) -> io::Result<()> {
        if self.finished {
            return Err(invalid_input("IPC stream already finished"));
        }
        if batch.schema.fields != self.schema.fields {
            return Err(invalid_input(
                "batch schema does not match the IPC stream writer's schema",
            ));
        }
        batch.validate().map_err(invalid_input)?;

        for (fi, (col, did)) in batch.columns.iter().zip(self.dict_ids.iter()).enumerate() {
            let Some(id) = *did else { continue };
            let dict_col = col
                .dictionary
                .as_ref()
                .ok_or_else(|| invalid_input("dictionary column without dictionary values"))?;
            let unchanged = self.last_dicts[fi]
                .as_ref()
                .is_some_and(|prev| prev.same_content(dict_col));
            if unchanged {
                continue;
            }
            let mut nodes = Vec::with_capacity(1);
            let mut buffers = Vec::with_capacity(3);
            let mut slices = Vec::with_capacity(3);
            let mut body_len = 0usize;
            collect_column_buffers(
                dict_col,
                &mut nodes,
                &mut buffers,
                &mut slices,
                &mut body_len,
            );
            let mut fb = FbBuilder::with_capacity(256);
            let rb_off = encode_record_batch_table(&mut fb, dict_col.len, &nodes, &buffers);
            let mut dfields = vec![(1, FbVal::Ref(rb_off))];
            if id != 0 {
                dfields.push((0, FbVal::I64(id)));
            }
            let db_off = fb.build_table(3, &dfields);
            let msg_bytes =
                encode_message(&mut fb, MSG_HEADER_DICTIONARY_BATCH, db_off, body_len);
            write_encapsulated_message(&mut self.writer, &msg_bytes, &slices)?;
            self.last_dicts[fi] = Some((**dict_col).clone());
        }

        let mut nodes = Vec::with_capacity(batch.columns.len());
        let mut buffers = Vec::with_capacity(batch.columns.len() * 3);
        let mut slices = Vec::with_capacity(batch.columns.len() * 3);
        let mut body_len = 0usize;
        for col in &batch.columns {
            collect_column_buffers(col, &mut nodes, &mut buffers, &mut slices, &mut body_len);
        }
        let mut fb = FbBuilder::with_capacity(256 + batch.columns.len() * 48);
        let rb_off = encode_record_batch_table(&mut fb, batch.num_rows, &nodes, &buffers);
        let msg_bytes = encode_message(&mut fb, MSG_HEADER_RECORD_BATCH, rb_off, body_len);
        write_encapsulated_message(&mut self.writer, &msg_bytes, &slices)
    }

    pub fn finish(mut self) -> io::Result<W> {
        self.write_eos()?;
        Ok(self.writer)
    }

    /// Write the end-of-stream marker without consuming the writer. Idempotent; later
    /// [`IpcStreamWriter::write_batch`] calls fail.
    pub fn finish_in_place(&mut self) -> io::Result<()> {
        self.write_eos()
    }

    fn write_eos(&mut self) -> io::Result<()> {
        if !self.finished {
            self.writer.write_all(&CONTINUATION_MARKER.to_le_bytes())?;
            self.writer.write_all(&0i32.to_le_bytes())?;
            self.finished = true;
        }
        Ok(())
    }
}

/// Convenience: write a schema and slice of batches as a complete Arrow IPC Stream into `w`.
/// The same checks as [`IpcStreamWriter::write_batch`] apply.
pub fn write_ipc_stream<W: Write>(
    w: W,
    schema: &Schema,
    batches: &[RecordBatch],
) -> io::Result<W> {
    let mut writer = IpcStreamWriter::try_new(w, schema)?;
    for b in batches {
        writer.write_batch(b)?;
    }
    writer.finish()
}

// -----------------------------------------------------------------------------
// Zero-Copy Arrow IPC Stream Reader (reads directly from Buffer64 / &[u8])
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct FbTable<'a> {
    buf: &'a [u8],
    table_pos: usize,
    vtable_pos: usize,
    vtable_len: usize,
}

impl<'a> FbTable<'a> {
    fn root(buf: &'a [u8]) -> Result<Self, String> {
        if buf.len() < 4 {
            return Err("FlatBuffer too short".into());
        }
        let root_off = read_u32(buf, 0)? as usize;
        Self::at(buf, root_off)
    }

    fn at(buf: &'a [u8], table_pos: usize) -> Result<Self, String> {
        if table_pos.saturating_add(4) > buf.len() {
            return Err("FlatBuffer table out of bounds".into());
        }
        let soff = read_i32(buf, table_pos)?;
        let vtable_pos = (table_pos as i64)
            .checked_sub(soff as i64)
            .and_then(|p| usize::try_from(p).ok())
            .ok_or("FlatBuffer vtable out of bounds")?;
        if vtable_pos.saturating_add(4) > buf.len() {
            return Err("FlatBuffer vtable out of bounds".into());
        }
        let vtable_len = read_u16(buf, vtable_pos)? as usize;
        if vtable_len < 4 || vtable_pos + vtable_len > buf.len() {
            return Err("invalid FlatBuffer vtable length".into());
        }
        Ok(Self {
            buf,
            table_pos,
            vtable_pos,
            vtable_len,
        })
    }

    fn field_pos(&self, slot: usize) -> Option<usize> {
        let off_in_vt = 4 + slot * 2;
        if off_in_vt + 2 > self.vtable_len {
            return None;
        }
        let foff = read_u16(self.buf, self.vtable_pos + off_in_vt).ok()? as usize;
        if foff == 0 {
            None
        } else {
            Some(self.table_pos + foff)
        }
    }

    fn u8(&self, slot: usize, dflt: u8) -> u8 {
        self.field_pos(slot)
            .and_then(|p| self.buf.get(p).copied())
            .unwrap_or(dflt)
    }

    fn bool(&self, slot: usize, dflt: bool) -> bool {
        self.u8(slot, u8::from(dflt)) != 0
    }

    fn i16(&self, slot: usize, dflt: i16) -> i16 {
        self.field_pos(slot)
            .and_then(|p| read_i16(self.buf, p).ok())
            .unwrap_or(dflt)
    }

    fn i32(&self, slot: usize, dflt: i32) -> i32 {
        self.field_pos(slot)
            .and_then(|p| read_i32(self.buf, p).ok())
            .unwrap_or(dflt)
    }

    fn i64(&self, slot: usize, dflt: i64) -> i64 {
        self.field_pos(slot)
            .and_then(|p| read_i64(self.buf, p).ok())
            .unwrap_or(dflt)
    }

    fn deref_pos(&self, slot: usize) -> Option<usize> {
        let p = self.field_pos(slot)?;
        let rel = read_u32(self.buf, p).ok()? as usize;
        Some(p + rel)
    }

    /// Number of elements in a vector field (0 when absent).
    fn vec_len(&self, slot: usize) -> Result<usize, String> {
        match self.deref_pos(slot) {
            None => Ok(0),
            Some(p) => Ok(read_u32(self.buf, p)? as usize),
        }
    }

    fn table(&self, slot: usize) -> Option<Result<FbTable<'a>, String>> {
        self.deref_pos(slot).map(|p| FbTable::at(self.buf, p))
    }

    fn str(&self, slot: usize) -> Result<Option<&'a str>, String> {
        let Some(p) = self.deref_pos(slot) else {
            return Ok(None);
        };
        let len = read_u32(self.buf, p)? as usize;
        if p.saturating_add(4).saturating_add(len) > self.buf.len() {
            return Err("FlatBuffer string out of bounds".into());
        }
        let s = std::str::from_utf8(&self.buf[p + 4..p + 4 + len])
            .map_err(|e| format!("invalid UTF-8 in FlatBuffer string: {e}"))?;
        Ok(Some(s))
    }

    fn table_vec(&self, slot: usize) -> Result<Vec<FbTable<'a>>, String> {
        let Some(p) = self.deref_pos(slot) else {
            return Ok(Vec::new());
        };
        let len = read_u32(self.buf, p)? as usize;
        if len.saturating_mul(4) > self.buf.len().saturating_sub(p + 4) {
            return Err("FlatBuffer vector out of bounds".into());
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let elem_p = p + 4 + i * 4;
            let rel = read_u32(self.buf, elem_p)? as usize;
            out.push(FbTable::at(self.buf, elem_p + rel)?);
        }
        Ok(out)
    }

    fn i64_pair_vec(&self, slot: usize) -> Result<Vec<(i64, i64)>, String> {
        let Some(p) = self.deref_pos(slot) else {
            return Ok(Vec::new());
        };
        let len = read_u32(self.buf, p)? as usize;
        if len.saturating_mul(16) > self.buf.len().saturating_sub(p + 4) {
            return Err("FlatBuffer struct vector out of bounds".into());
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let ep = p + 4 + i * 16;
            out.push((read_i64(self.buf, ep)?, read_i64(self.buf, ep + 8)?));
        }
        Ok(out)
    }
}

fn read_u16(b: &[u8], p: usize) -> Result<u16, String> {
    let s = b.get(p..p.saturating_add(2)).ok_or("FlatBuffer u16 out of bounds")?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}
fn read_i16(b: &[u8], p: usize) -> Result<i16, String> {
    let s = b.get(p..p.saturating_add(2)).ok_or("FlatBuffer i16 out of bounds")?;
    Ok(i16::from_le_bytes([s[0], s[1]]))
}
fn read_u32(b: &[u8], p: usize) -> Result<u32, String> {
    let s = b.get(p..p.saturating_add(4)).ok_or("FlatBuffer u32 out of bounds")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn read_i32(b: &[u8], p: usize) -> Result<i32, String> {
    let s = b.get(p..p.saturating_add(4)).ok_or("FlatBuffer i32 out of bounds")?;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn read_i64(b: &[u8], p: usize) -> Result<i64, String> {
    let s = b.get(p..p.saturating_add(8)).ok_or("FlatBuffer i64 out of bounds")?;
    Ok(i64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn decode_kv_vec(t: &FbTable<'_>, slot: usize) -> Result<Vec<(String, String)>, String> {
    let kvs = t.table_vec(slot)?;
    let mut out = Vec::with_capacity(kvs.len());
    for kv in kvs {
        let k = kv.str(0)?.unwrap_or("").to_string();
        let v = kv.str(1)?.unwrap_or("").to_string();
        out.push((k, v));
    }
    Ok(out)
}

fn decode_type(ty_tag: u8, ty_tbl: FbTable<'_>) -> Result<DataType, String> {
    match ty_tag {
        FB_TYPE_NULL => Ok(DataType::Null),
        FB_TYPE_BOOL => Ok(DataType::Bool),
        FB_TYPE_INT => {
            let bits = ty_tbl.i32(0, 0);
            let signed = ty_tbl.bool(1, false);
            match (bits, signed) {
                (8, true) => Ok(DataType::Int8),
                (8, false) => Ok(DataType::UInt8),
                (16, true) => Ok(DataType::Int16),
                (16, false) => Ok(DataType::UInt16),
                (32, true) => Ok(DataType::Int32),
                (32, false) => Ok(DataType::UInt32),
                (64, true) => Ok(DataType::Int64),
                (64, false) => Ok(DataType::UInt64),
                _ => Err(format!("unsupported Int bitWidth {bits}")),
            }
        }
        FB_TYPE_FLOATING_POINT => match ty_tbl.i16(0, 0) {
            PRECISION_SINGLE => Ok(DataType::Float32),
            PRECISION_DOUBLE => Ok(DataType::Float64),
            p => Err(format!("unsupported FloatingPoint precision {p}")),
        },
        FB_TYPE_UTF8 => Ok(DataType::Utf8),
        FB_TYPE_LARGE_UTF8 => Ok(DataType::LargeUtf8),
        FB_TYPE_BINARY => Ok(DataType::Binary),
        FB_TYPE_LARGE_BINARY => Ok(DataType::LargeBinary),
        FB_TYPE_FIXED_SIZE_BINARY => match ty_tbl.i32(0, 0) {
            w if w >= 0 => Ok(DataType::FixedSizeBinary(w)),
            w => Err(format!("negative FixedSizeBinary byteWidth {w}")),
        },
        other => Err(format!("unsupported Arrow IPC FlatBuffer Type tag {other}")),
    }
}

fn decode_column_from_body(
    dt: &DataType,
    nodes: &[(i64, i64)],
    node_idx: &mut usize,
    buffers: &[(i64, i64)],
    buf_idx: &mut usize,
    body: &Buffer64,
    dictionaries: &HashMap<i64, Column>,
    dict_id: Option<i64>,
) -> Result<Column, String> {
    let &(len_i64, nc_i64) = nodes
        .get(*node_idx)
        .ok_or("RecordBatch missing FieldNode")?;
    *node_idx += 1;
    let len = usize::try_from(len_i64).map_err(|_| "negative FieldNode length")?;
    let null_count = usize::try_from(nc_i64.max(0)).unwrap_or(0);

    let mut next_buf = || -> Result<Buffer64, String> {
        let &(off, blen) = buffers
            .get(*buf_idx)
            .ok_or("RecordBatch missing Buffer descriptor")?;
        *buf_idx += 1;
        let off = usize::try_from(off).map_err(|_| "negative Buffer offset")?;
        let blen = usize::try_from(blen).map_err(|_| "negative Buffer length")?;
        if off.checked_add(blen).map_or(true, |e| e > body.len()) {
            return Err("RecordBatch Buffer exceeds message body".into());
        }
        Ok(body.slice_bytes(off, blen))
    };

    match dt {
        DataType::Null => Ok(Column::new_null(len)),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {
            let vbuf = next_buf()?;
            let obuf = next_buf()?;
            let dbuf = next_buf()?;
            Ok(Column {
                data_type: dt.clone(),
                len,
                null_count,
                validity: (null_count > 0 && !vbuf.is_empty()).then_some(vbuf),
                offsets: Some(obuf),
                values: dbuf,
                dictionary: None,
            })
        }
        DataType::Dictionary { .. } => {
            let vbuf = next_buf()?;
            let ibuf = next_buf()?;
            let id = dict_id.ok_or("missing dictionary id for Dictionary field")?;
            let dict_col = dictionaries
                .get(&id)
                .ok_or_else(|| format!("DictionaryBatch for id {id} not received yet"))?
                .clone();
            Ok(Column {
                data_type: dt.clone(),
                len,
                null_count,
                validity: (null_count > 0 && !vbuf.is_empty()).then_some(vbuf),
                offsets: None,
                values: ibuf,
                dictionary: Some(Box::new(dict_col)),
            })
        }
        _ => {
            let vbuf = next_buf()?;
            let dbuf = next_buf()?;
            Ok(Column {
                data_type: dt.clone(),
                len,
                null_count,
                validity: (null_count > 0 && !vbuf.is_empty()).then_some(vbuf),
                offsets: None,
                values: dbuf,
                dictionary: None,
            })
        }
    }
}

/// Zero-copy decode of an Arrow IPC Stream from a 64-byte aligned [`Buffer64`].
///
/// Every returned column [`Buffer64`] slices straight into `stream_buf` without copying column data!
pub fn read_ipc_stream_zero_copy(
    stream_buf: &Buffer64,
) -> Result<(Schema, Vec<RecordBatch>), String> {
    let bytes = stream_buf.as_bytes();
    let mut pos = 0usize;
    let mut schema: Option<Schema> = None;
    let mut field_dict_ids: Vec<Option<i64>> = Vec::new();
    let mut dict_value_types: HashMap<i64, DataType> = HashMap::new();
    let mut dictionaries: HashMap<i64, Column> = HashMap::new();
    let mut batches = Vec::new();

    while pos < bytes.len() {
        if pos + 4 > bytes.len() {
            break;
        }
        let first = read_i32(bytes, pos)?;
        let meta_len = if first == CONTINUATION_MARKER {
            if pos + 8 > bytes.len() {
                return Err("truncated IPC message prefix".into());
            }
            let sz = read_i32(bytes, pos + 4)?;
            pos += 8;
            sz
        } else {
            // Legacy pre-0.15 message framing without continuation marker.
            pos += 4;
            first
        };
        if meta_len == 0 {
            break; // End-of-stream marker
        }
        let meta_len = usize::try_from(meta_len).map_err(|_| "negative IPC metadata size")?;
        if meta_len > bytes.len() - pos {
            return Err("truncated IPC metadata FlatBuffer".into());
        }
        let meta_slice = &bytes[pos..pos + meta_len];
        pos += meta_len;

        let msg = FbTable::root(meta_slice)?;
        let version = msg.i16(0, 0);
        if version != METADATA_VERSION_V4 && version != METADATA_VERSION_V5 {
            return Err(format!(
                "unsupported IPC MetadataVersion {version} (need V4 or V5)"
            ));
        }
        let header_type = msg.u8(1, 0);
        let body_len = usize::try_from(msg.i64(3, 0)).map_err(|_| "negative IPC bodyLength")?;
        if body_len > bytes.len() - pos {
            return Err("truncated IPC message body".into());
        }
        let body_buf = stream_buf.slice_bytes(pos, body_len);
        pos += body_len;

        match header_type {
            MSG_HEADER_SCHEMA => {
                if schema.is_some() {
                    return Err("second Schema message in IPC stream".into());
                }
                let st = msg.table(2).ok_or("Schema message missing header")??;
                // Schema.endianness: 0 = Little, 1 = Big. Buffers are used as native
                // little-endian bytes, so a big-endian stream would decode to garbage.
                if st.i16(0, 0) != 0 {
                    return Err("big-endian Arrow IPC streams are not supported".into());
                }
                let f_tables = st.table_vec(1)?;
                let mut fields = Vec::with_capacity(f_tables.len());
                field_dict_ids.clear();
                for ft in f_tables {
                    let name = ft.str(0)?.unwrap_or("").to_string();
                    if ft.vec_len(5)? > 0 {
                        return Err(format!("field `{name}` has children: nested types are not supported"));
                    }
                    let nullable = ft.bool(1, false);
                    let ty_tag = ft.u8(2, 0);
                    let ty_tbl = ft.table(3).ok_or("Field missing type table")??;
                    let val_dt = decode_type(ty_tag, ty_tbl)?;
                    let metadata = decode_kv_vec(&ft, 6)?;
                    if let Some(dict_res) = ft.table(4) {
                        let dtbl = dict_res?;
                        let did = dtbl.i64(0, 0);
                        let ordered = dtbl.bool(2, false);
                        let idx_dt = match dtbl.table(1) {
                            Some(it) => decode_type(FB_TYPE_INT, it?)?,
                            None => DataType::Int32,
                        };
                        dict_value_types.insert(did, val_dt.clone());
                        field_dict_ids.push(Some(did));
                        fields.push(Field {
                            name,
                            data_type: DataType::Dictionary {
                                index_type: Box::new(idx_dt),
                                value_type: Box::new(val_dt),
                                ordered,
                            },
                            nullable,
                            metadata,
                        });
                    } else {
                        field_dict_ids.push(None);
                        fields.push(Field {
                            name,
                            data_type: val_dt,
                            nullable,
                            metadata,
                        });
                    }
                }
                let metadata = decode_kv_vec(&st, 2)?;
                schema = Some(Schema { fields, metadata });
            }
            MSG_HEADER_DICTIONARY_BATCH => {
                let db = msg
                    .table(2)
                    .ok_or("DictionaryBatch message missing header")??;
                let id = db.i64(0, 0);
                if db.bool(2, false) {
                    return Err(format!(
                        "delta DictionaryBatch (id {id}) is not supported"
                    ));
                }
                let rb = db.table(1).ok_or("DictionaryBatch missing data")??;
                if rb.field_pos(3).is_some() {
                    return Err("compressed IPC bodies are not supported".into());
                }
                let dict_rows =
                    usize::try_from(rb.i64(0, 0)).map_err(|_| "negative dictionary length")?;
                let nodes = rb.i64_pair_vec(1)?;
                let buffers = rb.i64_pair_vec(2)?;
                let val_dt = dict_value_types
                    .get(&id)
                    .ok_or_else(|| format!("unknown dictionary id {id}"))?
                    .clone();
                let mut n_ix = 0;
                let mut b_ix = 0;
                let col = decode_column_from_body(
                    &val_dt,
                    &nodes,
                    &mut n_ix,
                    &buffers,
                    &mut b_ix,
                    &body_buf,
                    &dictionaries,
                    None,
                )?;
                if n_ix != nodes.len() || b_ix != buffers.len() {
                    return Err(format!(
                        "DictionaryBatch {id} has {} nodes / {} buffers, expected {n_ix} / {b_ix}",
                        nodes.len(),
                        buffers.len()
                    ));
                }
                if col.len != dict_rows {
                    return Err(format!(
                        "DictionaryBatch {id} declares {dict_rows} rows but its node has {}",
                        col.len
                    ));
                }
                col.validate()
                    .map_err(|e| format!("DictionaryBatch {id}: {e}"))?;
                let mut col = col;
                col.trim_to_len();
                dictionaries.insert(id, col);
            }
            MSG_HEADER_RECORD_BATCH => {
                let cur_schema = schema
                    .as_ref()
                    .ok_or("RecordBatch arrived before Schema message")?
                    .clone();
                let rb = msg.table(2).ok_or("RecordBatch message missing header")??;
                if rb.field_pos(3).is_some() {
                    return Err("compressed IPC bodies are not supported".into());
                }
                let num_rows = usize::try_from(rb.i64(0, 0)).map_err(|_| "negative batch rows")?;
                let nodes = rb.i64_pair_vec(1)?;
                let buffers = rb.i64_pair_vec(2)?;
                let mut n_ix = 0;
                let mut b_ix = 0;
                let mut columns = Vec::with_capacity(cur_schema.fields.len());
                for (f, did) in cur_schema.fields.iter().zip(field_dict_ids.iter()) {
                    columns.push(decode_column_from_body(
                        &f.data_type,
                        &nodes,
                        &mut n_ix,
                        &buffers,
                        &mut b_ix,
                        &body_buf,
                        &dictionaries,
                        *did,
                    )?);
                }
                if n_ix != nodes.len() || b_ix != buffers.len() {
                    return Err(format!(
                        "RecordBatch has {} nodes / {} buffers, schema needs {n_ix} / {b_ix}",
                        nodes.len(),
                        buffers.len()
                    ));
                }
                let mut batch = RecordBatch {
                    schema: cur_schema,
                    num_rows,
                    columns,
                };
                batch
                    .validate()
                    .map_err(|e| format!("RecordBatch {}: {e}", batches.len()))?;
                for c in &mut batch.columns {
                    c.trim_to_len();
                }
                batches.push(batch);
            }
            other => {
                return Err(format!(
                    "unsupported IPC message header type {other} (Tensor / SparseTensor?)"
                ));
            }
        }
    }

    let final_schema = schema.ok_or("empty Arrow IPC Stream (no Schema message)")?;
    Ok((final_schema, batches))
}

/// Read an Arrow IPC Stream from any byte slice (copies into a 64-byte aligned `Buffer64` first if needed).
pub fn read_ipc_stream(bytes: &[u8]) -> Result<(Schema, Vec<RecordBatch>), String> {
    let aligned = Buffer64::from_bytes(bytes);
    read_ipc_stream_zero_copy(&aligned)
}

#[cfg(test)]
mod tests {
    //! Hand-built messages for the features the reader must refuse rather than misread.

    use super::*;

    fn frame(out: &mut Vec<u8>, msg: &[u8], body: &[u8]) {
        write_encapsulated_message(out, msg, &[body]).unwrap();
    }

    /// Schema message with one `int32` field; `endianness` 0 = Little, 1 = Big.
    fn schema_msg(endianness: i16, nested: bool) -> Vec<u8> {
        let mut fb = FbBuilder::with_capacity(256);
        let name = fb.create_string("x");
        let (tag, ty) = encode_type_table(&mut fb, &DataType::Int32);
        let children = if nested {
            let child = encode_field(&mut fb, &Field::new("c", DataType::Int32, false), None);
            fb.create_offset_vector(&[child])
        } else {
            fb.create_offset_vector(&[])
        };
        let field = fb.build_table(
            7,
            &[
                (0, FbVal::Ref(name)),
                (2, FbVal::U8(tag)),
                (3, FbVal::Ref(ty)),
                (5, FbVal::Ref(children)),
            ],
        );
        let fields = fb.create_offset_vector(&[field]);
        let mut sf = vec![(1, FbVal::Ref(fields))];
        if endianness != 0 {
            sf.push((0, FbVal::I16(endianness)));
        }
        let st = fb.build_table(4, &sf);
        encode_message(&mut fb, MSG_HEADER_SCHEMA, st, 0)
    }

    /// One-row `int32` RecordBatch message, optionally with a `compression` table.
    fn batch_msg(compressed: bool) -> (Vec<u8>, Vec<u8>) {
        let body = 7i32.to_le_bytes().to_vec();
        let mut fb = FbBuilder::with_capacity(256);
        let nodes = fb.create_i64_pair_vector(&[(1, 0)]);
        let bufs = fb.create_i64_pair_vector(&[(0, 0), (0, 4)]);
        let mut f = vec![
            (0, FbVal::I64(1)),
            (1, FbVal::Ref(nodes)),
            (2, FbVal::Ref(bufs)),
        ];
        if compressed {
            // BodyCompression { codec: LZ4_FRAME (0), method: BUFFER (0) }
            let comp = fb.build_table(2, &[(0, FbVal::U8(0))]);
            f.push((3, FbVal::Ref(comp)));
        }
        let rb = fb.build_table(5, &f);
        (encode_message(&mut fb, MSG_HEADER_RECORD_BATCH, rb, 64), body)
    }

    fn stream(parts: &[(Vec<u8>, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        for (m, b) in parts {
            frame(&mut out, m, b);
        }
        out.extend_from_slice(&CONTINUATION_MARKER.to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out
    }

    #[test]
    fn hand_built_plain_stream_reads() {
        let bytes = stream(&[(schema_msg(0, false), vec![]), batch_msg(false)]);
        let (schema, batches) = read_ipc_stream(&bytes).unwrap();
        assert_eq!(schema.fields[0].data_type, DataType::Int32);
        assert_eq!(batches[0].columns[0].values_typed::<i32>(), &[7]);
    }

    #[test]
    fn big_endian_schema_is_rejected() {
        let bytes = stream(&[(schema_msg(1, false), vec![])]);
        let err = read_ipc_stream(&bytes).unwrap_err();
        assert!(err.contains("big-endian"), "{err}");
    }

    #[test]
    fn nested_field_is_rejected() {
        let bytes = stream(&[(schema_msg(0, true), vec![])]);
        let err = read_ipc_stream(&bytes).unwrap_err();
        assert!(err.contains("nested"), "{err}");
    }

    #[test]
    fn compressed_batch_is_rejected() {
        let bytes = stream(&[(schema_msg(0, false), vec![]), batch_msg(true)]);
        let err = read_ipc_stream(&bytes).unwrap_err();
        assert!(err.contains("compressed"), "{err}");
    }

    #[test]
    fn delta_dictionary_is_rejected() {
        let mut fb = FbBuilder::with_capacity(256);
        let nodes = fb.create_i64_pair_vector(&[(0, 0)]);
        let bufs = fb.create_i64_pair_vector(&[(0, 0), (0, 0), (0, 0)]);
        let rb = fb.build_table(5, &[(1, FbVal::Ref(nodes)), (2, FbVal::Ref(bufs))]);
        let db = fb.build_table(3, &[(1, FbVal::Ref(rb)), (2, FbVal::U8(1))]);
        let msg = encode_message(&mut fb, MSG_HEADER_DICTIONARY_BATCH, db, 0);
        let bytes = stream(&[(schema_msg(0, false), vec![]), (msg, vec![])]);
        let err = read_ipc_stream(&bytes).unwrap_err();
        assert!(err.contains("delta"), "{err}");
    }

    #[test]
    fn tensor_message_is_rejected() {
        let mut fb = FbBuilder::with_capacity(64);
        let t = fb.build_table(0, &[]);
        let msg = encode_message(&mut fb, 4, t, 0);
        let bytes = stream(&[(schema_msg(0, false), vec![]), (msg, vec![])]);
        let err = read_ipc_stream(&bytes).unwrap_err();
        assert!(err.contains("header type 4"), "{err}");
    }

    #[test]
    fn old_metadata_version_is_rejected() {
        let mut fb = FbBuilder::with_capacity(64);
        let t = fb.build_table(4, &[]);
        let root = fb.build_table(
            5,
            &[(0, FbVal::I16(2)), (1, FbVal::U8(MSG_HEADER_SCHEMA)), (2, FbVal::Ref(t))],
        );
        let msg = fb.finish(root);
        let err = read_ipc_stream(&stream(&[(msg, vec![])])).unwrap_err();
        assert!(err.contains("MetadataVersion"), "{err}");
    }
}
