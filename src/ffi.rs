// Licensed under the Apache License, Version 2.0.

//! Apache Arrow C Data Interface & C Stream Interface (`ArrowSchema`, `ArrowArray`, `ArrowArrayStream`).
//!
//! Byte-for-byte compatible with Apache C `nanoarrow` (`<nanoarrow/nanoarrow.h>`).
//! Supports zero-copy export (`rnanoarrow -> C nanoarrow`) and zero-copy import
//! (`C nanoarrow -> rnanoarrow`), allowing seamless full cycles (`nanoarrow -> rnanoarrow -> nanoarrow`).

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::Arc;

use crate::buffer::{bitmap_get, Buffer64};
use crate::schema::{decode_c_metadata, encode_c_metadata, Column, DataType, Field, RecordBatch, Schema};

pub const ARROW_FLAG_DICTIONARY_ORDERED: i64 = 1;
pub const ARROW_FLAG_NULLABLE: i64 = 2;
pub const ARROW_FLAG_MAP_KEYS_SORTED: i64 = 4;

#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<unsafe extern "C" fn(*mut ArrowSchema)>,
    pub private_data: *mut c_void,
}

impl ArrowSchema {
    pub const fn empty() -> Self {
        Self {
            format: ptr::null(),
            name: ptr::null(),
            metadata: ptr::null(),
            flags: 0,
            n_children: 0,
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }

    pub fn is_released(&self) -> bool {
        self.release.is_none()
    }
}

impl Drop for ArrowSchema {
    fn drop(&mut self) {
        if let Some(rel) = self.release {
            unsafe { rel(self as *mut ArrowSchema) };
        }
    }
}

#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    pub private_data: *mut c_void,
}

impl ArrowArray {
    pub const fn empty() -> Self {
        Self {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: ptr::null_mut(),
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }

    pub fn is_released(&self) -> bool {
        self.release.is_none()
    }
}

impl Drop for ArrowArray {
    fn drop(&mut self) {
        if let Some(rel) = self.release {
            unsafe { rel(self as *mut ArrowArray) };
        }
    }
}

#[repr(C)]
pub struct ArrowArrayStream {
    pub get_schema: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowSchema) -> c_int>,
    pub get_next: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int>,
    pub get_last_error: Option<unsafe extern "C" fn(*mut ArrowArrayStream) -> *const c_char>,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArrayStream)>,
    pub private_data: *mut c_void,
}

impl ArrowArrayStream {
    pub const fn empty() -> Self {
        Self {
            get_schema: None,
            get_next: None,
            get_last_error: None,
            release: None,
            private_data: ptr::null_mut(),
        }
    }
}

impl Drop for ArrowArrayStream {
    fn drop(&mut self) {
        if let Some(rel) = self.release {
            unsafe { rel(self as *mut ArrowArrayStream) };
        }
    }
}

// -----------------------------------------------------------------------------
// Export: rnanoarrow -> ArrowSchema / ArrowArray / ArrowArrayStream (Zero-Copy)
// -----------------------------------------------------------------------------

struct SchemaPrivate {
    _format: CString,
    _name: CString,
    _metadata: Option<Vec<u8>>,
    children_ptrs: Vec<*mut ArrowSchema>,
    dict_ptr: *mut ArrowSchema,
}

unsafe extern "C" fn release_schema_cb(schema: *mut ArrowSchema) {
    if schema.is_null() {
        return;
    }
    let s = unsafe { &mut *schema };
    if s.release.is_none() {
        return;
    }
    if !s.private_data.is_null() {
        let priv_box = unsafe { Box::from_raw(s.private_data as *mut SchemaPrivate) };
        for child_ptr in priv_box.children_ptrs {
            if !child_ptr.is_null() {
                // Dropping Box<ArrowSchema> invokes its Drop, which calls its release callback.
                let _ = unsafe { Box::from_raw(child_ptr) };
            }
        }
        if !priv_box.dict_ptr.is_null() {
            let _ = unsafe { Box::from_raw(priv_box.dict_ptr) };
        }
    }
    s.format = ptr::null();
    s.name = ptr::null();
    s.metadata = ptr::null();
    s.n_children = 0;
    s.children = ptr::null_mut();
    s.dictionary = ptr::null_mut();
    s.private_data = ptr::null_mut();
    s.release = None;
}

/// Export a single [`Field`] into an [`ArrowSchema`].
pub fn export_field(field: &Field) -> ArrowSchema {
    let format = CString::new(field.data_type.c_format()).expect("valid format CString");
    let name = CString::new(field.name.as_str()).expect("field name contains NUL");
    let metadata = encode_c_metadata(&field.metadata);
    let mut flags = if field.nullable { ARROW_FLAG_NULLABLE } else { 0 };

    let dict_ptr = match &field.data_type {
        DataType::Dictionary {
            value_type,
            ordered,
            ..
        } => {
            if *ordered {
                flags |= ARROW_FLAG_DICTIONARY_ORDERED;
            }
            let dict_field = Field::new("", (**value_type).clone(), true);
            Box::into_raw(Box::new(export_field(&dict_field)))
        }
        _ => ptr::null_mut(),
    };

    let priv_box = Box::new(SchemaPrivate {
        _format: format,
        _name: name,
        _metadata: metadata,
        children_ptrs: Vec::new(),
        dict_ptr,
    });

    let fmt_ptr = priv_box._format.as_ptr();
    let name_ptr = priv_box._name.as_ptr();
    let meta_ptr = priv_box
        ._metadata
        .as_ref()
        .map_or(ptr::null(), |m| m.as_ptr() as *const c_char);
    let d_ptr = priv_box.dict_ptr;

    ArrowSchema {
        format: fmt_ptr,
        name: name_ptr,
        metadata: meta_ptr,
        flags,
        n_children: 0,
        children: ptr::null_mut(),
        dictionary: d_ptr,
        release: Some(release_schema_cb),
        private_data: Box::into_raw(priv_box) as *mut c_void,
    }
}

/// Export a [`Schema`] as a top-level Struct (`"+s"`) [`ArrowSchema`] (standard RecordBatch C ABI).
pub fn export_schema(schema: &Schema) -> ArrowSchema {
    let format = CString::new("+s").unwrap();
    let name = CString::new("").unwrap();
    let metadata = encode_c_metadata(&schema.metadata);

    let children_ptrs: Vec<*mut ArrowSchema> = schema
        .fields
        .iter()
        .map(|f| Box::into_raw(Box::new(export_field(f))))
        .collect();

    let n_children = children_ptrs.len() as i64;
    let mut priv_box = Box::new(SchemaPrivate {
        _format: format,
        _name: name,
        _metadata: metadata,
        children_ptrs,
        dict_ptr: ptr::null_mut(),
    });

    let fmt_ptr = priv_box._format.as_ptr();
    let name_ptr = priv_box._name.as_ptr();
    let meta_ptr = priv_box
        ._metadata
        .as_ref()
        .map_or(ptr::null(), |m| m.as_ptr() as *const c_char);
    let children_arr_ptr = if n_children > 0 {
        priv_box.children_ptrs.as_mut_ptr()
    } else {
        ptr::null_mut()
    };

    ArrowSchema {
        format: fmt_ptr,
        name: name_ptr,
        metadata: meta_ptr,
        flags: 0,
        n_children,
        children: children_arr_ptr,
        dictionary: ptr::null_mut(),
        release: Some(release_schema_cb),
        private_data: Box::into_raw(priv_box) as *mut c_void,
    }
}

struct ArrayPrivate {
    _buffers_keepalive: Vec<Buffer64>,
    buffer_ptrs: Vec<*const c_void>,
    children_ptrs: Vec<*mut ArrowArray>,
    dict_ptr: *mut ArrowArray,
}

unsafe extern "C" fn release_array_cb(array: *mut ArrowArray) {
    if array.is_null() {
        return;
    }
    let a = unsafe { &mut *array };
    if a.release.is_none() {
        return;
    }
    if !a.private_data.is_null() {
        let priv_box = unsafe { Box::from_raw(a.private_data as *mut ArrayPrivate) };
        for child_ptr in priv_box.children_ptrs {
            if !child_ptr.is_null() {
                let _ = unsafe { Box::from_raw(child_ptr) };
            }
        }
        if !priv_box.dict_ptr.is_null() {
            let _ = unsafe { Box::from_raw(priv_box.dict_ptr) };
        }
    }
    a.length = 0;
    a.null_count = 0;
    a.offset = 0;
    a.n_buffers = 0;
    a.n_children = 0;
    a.buffers = ptr::null_mut();
    a.children = ptr::null_mut();
    a.dictionary = ptr::null_mut();
    a.private_data = ptr::null_mut();
    a.release = None;
}

/// Export a [`Column`] into an [`ArrowArray`] with zero copy (retains `Buffer64` `Arc`s until released).
///
/// The column is checked with [`Column::validate`] first: the C side trusts the buffer sizes
/// implied by `length`, so an inconsistent column would let it read out of bounds.
pub fn export_column(col: &Column) -> Result<ArrowArray, String> {
    col.validate()?;
    Ok(export_column_unchecked(col))
}

fn export_column_unchecked(col: &Column) -> ArrowArray {
    let mut keepalive = Vec::with_capacity(3);
    let mut buffer_ptrs = Vec::with_capacity(3);

    match &col.data_type {
        DataType::Null => {
            // Null arrays have 0 buffers per Arrow C Data Interface spec.
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {
            // 3 buffers: [validity, offsets, data]
            match &col.validity {
                Some(v) if col.null_count > 0 => {
                    buffer_ptrs.push(v.as_ptr() as *const c_void);
                    keepalive.push(v.clone());
                }
                _ => buffer_ptrs.push(ptr::null()),
            }
            let offs = col
                .offsets
                .as_ref()
                .expect("variable-width column missing offsets buffer");
            buffer_ptrs.push(offs.as_ptr() as *const c_void);
            keepalive.push(offs.clone());

            buffer_ptrs.push(col.values.as_ptr() as *const c_void);
            keepalive.push(col.values.clone());
        }
        _ => {
            // Fixed-width, Bool, FixedSizeBinary, Dictionary indices: 2 buffers [validity, values]
            match &col.validity {
                Some(v) if col.null_count > 0 => {
                    buffer_ptrs.push(v.as_ptr() as *const c_void);
                    keepalive.push(v.clone());
                }
                _ => buffer_ptrs.push(ptr::null()),
            }
            buffer_ptrs.push(col.values.as_ptr() as *const c_void);
            keepalive.push(col.values.clone());
        }
    }

    let dict_ptr = match &col.dictionary {
        Some(d) => Box::into_raw(Box::new(export_column_unchecked(d))),
        None => ptr::null_mut(),
    };

    let n_buffers = buffer_ptrs.len() as i64;
    let mut priv_box = Box::new(ArrayPrivate {
        _buffers_keepalive: keepalive,
        buffer_ptrs,
        children_ptrs: Vec::new(),
        dict_ptr,
    });

    let bufs_ptr = if n_buffers > 0 {
        priv_box.buffer_ptrs.as_mut_ptr()
    } else {
        ptr::null_mut()
    };
    let d_ptr = priv_box.dict_ptr;

    ArrowArray {
        length: col.len as i64,
        null_count: col.null_count as i64,
        offset: 0,
        n_buffers,
        n_children: 0,
        buffers: bufs_ptr,
        children: ptr::null_mut(),
        dictionary: d_ptr,
        release: Some(release_array_cb),
        private_data: Box::into_raw(priv_box) as *mut c_void,
    }
}

/// Export a [`RecordBatch`] into a top-level Struct `(ArrowArray, ArrowSchema)` pair with zero copy.
///
/// The batch is checked with [`RecordBatch::validate`] first (see [`export_column`]).
pub fn export_record_batch(batch: &RecordBatch) -> Result<(ArrowArray, ArrowSchema), String> {
    batch.validate()?;
    let schema = export_schema(&batch.schema);
    let array = export_batch_array_only(batch);
    Ok((array, schema))
}

/// `batch` must already have passed [`RecordBatch::validate`].
fn export_batch_array_only(batch: &RecordBatch) -> ArrowArray {
    // Top-level struct array has 1 validity buffer (null -> all valid) and N children.
    let buffer_ptrs = vec![ptr::null()];
    let children_ptrs: Vec<*mut ArrowArray> = batch
        .columns
        .iter()
        .map(|c| Box::into_raw(Box::new(export_column_unchecked(c))))
        .collect();
    let n_children = children_ptrs.len() as i64;

    let mut priv_box = Box::new(ArrayPrivate {
        _buffers_keepalive: Vec::new(),
        buffer_ptrs,
        children_ptrs,
        dict_ptr: ptr::null_mut(),
    });

    let bufs_ptr = priv_box.buffer_ptrs.as_mut_ptr();
    let ch_ptr = if n_children > 0 {
        priv_box.children_ptrs.as_mut_ptr()
    } else {
        ptr::null_mut()
    };

    ArrowArray {
        length: batch.num_rows as i64,
        null_count: 0,
        offset: 0,
        n_buffers: 1,
        n_children,
        buffers: bufs_ptr,
        children: ch_ptr,
        dictionary: ptr::null_mut(),
        release: Some(release_array_cb),
        private_data: Box::into_raw(priv_box) as *mut c_void,
    }
}

struct StreamPrivate {
    schema: Schema,
    iter: Box<dyn Iterator<Item = Result<RecordBatch, String>> + Send>,
    last_error: Option<CString>,
}

unsafe extern "C" fn stream_get_schema_cb(
    stream: *mut ArrowArrayStream,
    out: *mut ArrowSchema,
) -> c_int {
    if stream.is_null() || out.is_null() {
        return libc_einval();
    }
    let st = unsafe { &mut *((*stream).private_data as *mut StreamPrivate) };
    let exported = export_schema(&st.schema);
    unsafe { ptr::write(out, exported) };
    0
}

unsafe extern "C" fn stream_get_next_cb(
    stream: *mut ArrowArrayStream,
    out: *mut ArrowArray,
) -> c_int {
    if stream.is_null() || out.is_null() {
        return libc_einval();
    }
    let st = unsafe { &mut *((*stream).private_data as *mut StreamPrivate) };
    match st.iter.next() {
        None => {
            unsafe { ptr::write(out, ArrowArray::empty()) };
            0
        }
        Some(Ok(batch)) => {
            let checked = if batch.schema.fields != st.schema.fields {
                Err("batch schema does not match the stream schema".to_string())
            } else {
                batch.validate()
            };
            match checked {
                Ok(()) => {
                    let exported = export_batch_array_only(&batch);
                    unsafe { ptr::write(out, exported) };
                    0
                }
                Err(msg) => {
                    st.last_error = CString::new(msg).ok();
                    libc_einval()
                }
            }
        }
        Some(Err(msg)) => {
            st.last_error = CString::new(msg).ok();
            libc_eio()
        }
    }
}

unsafe extern "C" fn stream_get_last_error_cb(stream: *mut ArrowArrayStream) -> *const c_char {
    if stream.is_null() || unsafe { (*stream).private_data.is_null() } {
        return ptr::null();
    }
    let st = unsafe { &*((*stream).private_data as *const StreamPrivate) };
    st.last_error.as_ref().map_or(ptr::null(), |s| s.as_ptr())
}

unsafe extern "C" fn stream_release_cb(stream: *mut ArrowArrayStream) {
    if stream.is_null() {
        return;
    }
    let s = unsafe { &mut *stream };
    if s.release.is_none() {
        return;
    }
    if !s.private_data.is_null() {
        let _ = unsafe { Box::from_raw(s.private_data as *mut StreamPrivate) };
    }
    s.get_schema = None;
    s.get_next = None;
    s.get_last_error = None;
    s.private_data = ptr::null_mut();
    s.release = None;
}

const fn libc_einval() -> c_int {
    22
}
const fn libc_eio() -> c_int {
    5
}

/// Export an iterator of [`RecordBatch`]es as an [`ArrowArrayStream`].
pub fn export_array_stream<I>(schema: Schema, batches: I) -> ArrowArrayStream
where
    I: IntoIterator<Item = Result<RecordBatch, String>>,
    I::IntoIter: Send + 'static,
{
    let priv_box = Box::new(StreamPrivate {
        schema,
        iter: Box::new(batches.into_iter()),
        last_error: None,
    });
    ArrowArrayStream {
        get_schema: Some(stream_get_schema_cb),
        get_next: Some(stream_get_next_cb),
        get_last_error: Some(stream_get_last_error_cb),
        release: Some(stream_release_cb),
        private_data: Box::into_raw(priv_box) as *mut c_void,
    }
}

// -----------------------------------------------------------------------------
// Import: ArrowSchema / ArrowArray / ArrowArrayStream -> rnanoarrow (Zero-Copy)
// -----------------------------------------------------------------------------

/// Keeps a moved C `ArrowArray` alive until all zero-copy `Buffer64` views drop; then calls C `release`.
struct ForeignArrayKeeper(ArrowArray);
unsafe impl Send for ForeignArrayKeeper {}
unsafe impl Sync for ForeignArrayKeeper {}

/// Import an [`ArrowSchema`] into a [`Field`]. Does not consume `schema`.
///
/// # Safety
/// `schema` must point to a valid, unreleased `ArrowSchema`.
pub unsafe fn import_field(schema: &ArrowSchema) -> Result<Field, String> {
    if schema.is_released() || schema.format.is_null() {
        return Err("cannot import released or null ArrowSchema".into());
    }
    let fmt = unsafe { CStr::from_ptr(schema.format) }
        .to_str()
        .map_err(|e| format!("invalid UTF-8 in ArrowSchema.format: {e}"))?;
    let name = if schema.name.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(schema.name) }
            .to_str()
            .map_err(|e| format!("invalid UTF-8 in ArrowSchema.name: {e}"))?
            .to_string()
    };
    let metadata = unsafe { decode_c_metadata(schema.metadata)? };
    let nullable = (schema.flags & ARROW_FLAG_NULLABLE) != 0;

    let base_dt = DataType::from_c_format(fmt)?;
    let data_type = if !schema.dictionary.is_null() {
        let dict_field = unsafe { import_field(&*schema.dictionary)? };
        let ordered = (schema.flags & ARROW_FLAG_DICTIONARY_ORDERED) != 0;
        DataType::Dictionary {
            index_type: Box::new(base_dt),
            value_type: Box::new(dict_field.data_type),
            ordered,
        }
    } else {
        base_dt
    };

    Ok(Field {
        name,
        data_type,
        nullable,
        metadata,
    })
}

/// Import a top-level Struct (`"+s"`) [`ArrowSchema`] into a [`Schema`].
///
/// # Safety
/// `schema` must be a valid, unreleased Struct `ArrowSchema`.
pub unsafe fn import_schema(schema: &ArrowSchema) -> Result<Schema, String> {
    if schema.is_released() || schema.format.is_null() {
        return Err("cannot import released or null ArrowSchema".into());
    }
    let fmt = unsafe { CStr::from_ptr(schema.format) }
        .to_str()
        .map_err(|e| format!("invalid UTF-8 in ArrowSchema.format: {e}"))?;
    if fmt != "+s" {
        return Err(format!("expected top-level `+s` RecordBatch schema, got `{fmt}`"));
    }
    let metadata = unsafe { decode_c_metadata(schema.metadata)? };
    let n = usize::try_from(schema.n_children)
        .map_err(|_| format!("negative ArrowSchema.n_children {}", schema.n_children))?;
    if n > 0 && schema.children.is_null() {
        return Err(format!("ArrowSchema has {n} children but a null children pointer"));
    }
    let mut fields = Vec::with_capacity(n);
    for i in 0..n {
        let ch = unsafe { *schema.children.add(i) };
        if ch.is_null() {
            return Err(format!("null child ArrowSchema at index {i}"));
        }
        fields.push(unsafe { import_field(&*ch)? });
    }
    Ok(Schema { fields, metadata })
}

/// Validity bitmap for rows `offset .. offset + len` of a foreign bitmap.
///
/// The C Data Interface lets producers omit the bitmap only when there are no nulls, so a null
/// pointer with a non-zero `null_count` is an error rather than "all valid".
fn slice_validity_with_offset(
    raw_ptr: *const u8,
    offset: usize,
    len: usize,
    null_count_hint: i64,
    owner: &Arc<dyn Send + Sync>,
) -> Result<(Option<Buffer64>, usize), String> {
    if len == 0 {
        return Ok((None, 0));
    }
    if raw_ptr.is_null() {
        if null_count_hint > 0 {
            return Err(format!(
                "null_count is {null_count_hint} but the validity buffer is null"
            ));
        }
        return Ok((None, 0));
    }
    if offset == 0 {
        let byte_len = len.div_ceil(8);
        let nc = if null_count_hint >= 0 {
            null_count_hint as usize
        } else {
            let sl = unsafe { std::slice::from_raw_parts(raw_ptr, byte_len) };
            (0..len).filter(|&i| !bitmap_get(sl, i)).count()
        };
        if nc == 0 {
            return Ok((None, 0));
        }
        let buf = unsafe { Buffer64::from_foreign(raw_ptr, byte_len, owner.clone()) };
        Ok((Some(buf), nc))
    } else {
        // Non-zero bit offset: re-pack bitmap cleanly to offset 0.
        let total_bytes = (offset + len).div_ceil(8);
        let sl = unsafe { std::slice::from_raw_parts(raw_ptr, total_bytes) };
        let mut bm = crate::buffer::BitmapBuilder::with_capacity(len);
        for i in 0..len {
            bm.push(bitmap_get(sl, offset + i));
        }
        let (buf, nc) = bm.finish();
        Ok(((nc > 0).then_some(buf), nc))
    }
}

/// Re-pack `len` bits starting at bit `offset` into a fresh offset-0 bitmap.
fn repack_bits(raw_ptr: *const u8, offset: usize, len: usize) -> Buffer64 {
    let sl = unsafe { std::slice::from_raw_parts(raw_ptr, (offset + len).div_ceil(8)) };
    let mut bm = crate::buffer::BitmapBuilder::with_capacity(len);
    for i in 0..len {
        bm.push(bitmap_get(sl, offset + i));
    }
    bm.finish().0
}

/// Import a variable-width array (`O` = `i32` or `i64` offsets) rows `offset .. offset + len`.
unsafe fn import_var_width<O>(
    arr_offs: *const u8,
    arr_data: *const u8,
    offset: usize,
    len: usize,
    owner: &Arc<dyn Send + Sync>,
) -> Result<(Buffer64, Buffer64), String>
where
    O: crate::buffer::ArrowPrimitive + Into<i64> + TryFrom<i64>,
{
    let width = std::mem::size_of::<O>();
    if arr_offs.is_null() {
        return Err("null offsets buffer on variable-width ArrowArray".into());
    }
    if (arr_offs as usize) % width != 0 {
        return Err(format!("offsets buffer is not {width}-byte aligned"));
    }
    let offs_slice =
        unsafe { std::slice::from_raw_parts((arr_offs as *const O).add(offset), len + 1) };
    let base: i64 = offs_slice[0].into();
    let end: i64 = offs_slice[len].into();
    if base < 0 || end < base {
        return Err(format!("invalid offsets range {base}..{end}"));
    }
    let base_byte = usize::try_from(base).map_err(|_| "offset does not fit usize")?;
    let end_byte = usize::try_from(end).map_err(|_| "offset does not fit usize")?;
    let data_len = end_byte - base_byte;
    if data_len > 0 && arr_data.is_null() {
        return Err("null data buffer on non-empty variable-width ArrowArray".into());
    }
    if offset == 0 && base_byte == 0 {
        let obuf = unsafe { Buffer64::from_foreign(arr_offs, (len + 1) * width, owner.clone()) };
        let vbuf = unsafe { Buffer64::from_foreign(arr_data, end_byte, owner.clone()) };
        Ok((obuf, vbuf))
    } else {
        let mut norm = crate::buffer::Vec64::<O>::with_capacity(len + 1);
        for &o in offs_slice {
            let v: i64 = o.into();
            // `v - base` is >= 0 for monotonic offsets; validate() rejects the rest afterwards.
            let rel = O::try_from(v - base).map_err(|_| "offset out of range")?;
            norm.push(rel);
        }
        let vbuf = if data_len == 0 {
            Buffer64::empty()
        } else {
            unsafe { Buffer64::from_foreign(arr_data.add(base_byte), data_len, owner.clone()) }
        };
        Ok((norm.into_buffer(), vbuf))
    }
}

/// Import one column.
///
/// `parent_offset` is the offset of an enclosing struct array (the C Data Interface applies it on
/// top of the child's own offset); `len` is the number of rows to take.
unsafe fn import_column_ref(
    arr: &ArrowArray,
    data_type: &DataType,
    owner: &Arc<dyn Send + Sync>,
    parent_offset: usize,
    len: usize,
) -> Result<Column, String> {
    if arr.is_released() {
        return Err("cannot import released ArrowArray".into());
    }
    let own_len = usize::try_from(arr.length).map_err(|_| "negative ArrowArray.length")?;
    let own_offset = usize::try_from(arr.offset).map_err(|_| "negative ArrowArray.offset")?;
    let n_bufs = usize::try_from(arr.n_buffers).map_err(|_| "negative ArrowArray.n_buffers")?;
    if n_bufs > 0 && arr.buffers.is_null() {
        return Err(format!("ArrowArray has {n_bufs} buffers but a null buffers pointer"));
    }
    let end = parent_offset
        .checked_add(len)
        .ok_or("ArrowArray offset + length overflows")?;
    if end > own_len {
        return Err(format!(
            "ArrowArray of length {own_len} cannot supply rows {parent_offset}..{end}"
        ));
    }
    let offset = own_offset
        .checked_add(parent_offset)
        .ok_or("ArrowArray offset overflows")?;
    // A parent slice makes the producer's null_count meaningless for our rows: recount.
    let null_hint = if parent_offset == 0 && len == own_len {
        arr.null_count
    } else {
        -1
    };

    let need_bufs = |n: usize, what: &str| -> Result<(), String> {
        if n_bufs < n {
            Err(format!("{what} ArrowArray needs {n} buffers, got {n_bufs}"))
        } else {
            Ok(())
        }
    };
    let buf_ptr = |idx: usize| -> *const u8 {
        if idx >= n_bufs {
            ptr::null()
        } else {
            unsafe { (*arr.buffers.add(idx)) as *const u8 }
        }
    };
    let values_ptr = |what: &str| -> Result<*const u8, String> {
        let p = buf_ptr(1);
        if p.is_null() && len > 0 {
            Err(format!("null values buffer on non-empty {what} ArrowArray"))
        } else {
            Ok(p)
        }
    };

    let col = match data_type {
        DataType::Null => Column::new_null(len),
        DataType::Bool => {
            need_bufs(2, "Bool")?;
            let (validity, null_count) =
                slice_validity_with_offset(buf_ptr(0), offset, len, null_hint, owner)?;
            let vp = values_ptr("Bool")?;
            let vals = if len == 0 {
                Buffer64::empty()
            } else if offset == 0 {
                unsafe { Buffer64::from_foreign(vp, len.div_ceil(8), owner.clone()) }
            } else {
                repack_bits(vp, offset, len)
            };
            Column {
                data_type: DataType::Bool,
                len,
                null_count,
                validity,
                offsets: None,
                values: vals,
                dictionary: None,
            }
        }
        DataType::Utf8 | DataType::Binary | DataType::LargeUtf8 | DataType::LargeBinary => {
            need_bufs(3, "variable-width")?;
            let (validity, null_count) =
                slice_validity_with_offset(buf_ptr(0), offset, len, null_hint, owner)?;
            let (offsets, values) = if matches!(data_type, DataType::Utf8 | DataType::Binary) {
                unsafe { import_var_width::<i32>(buf_ptr(1), buf_ptr(2), offset, len, owner)? }
            } else {
                unsafe { import_var_width::<i64>(buf_ptr(1), buf_ptr(2), offset, len, owner)? }
            };
            Column {
                data_type: data_type.clone(),
                len,
                null_count,
                validity,
                offsets: Some(offsets),
                values,
                dictionary: None,
            }
        }
        DataType::Dictionary {
            index_type,
            value_type,
            ..
        } => {
            need_bufs(2, "Dictionary")?;
            if arr.dictionary.is_null() {
                return Err("Dictionary ArrowArray has null dictionary pointer".into());
            }
            let width = index_type
                .byte_width()
                .ok_or_else(|| "invalid dictionary index_type".to_string())?;
            let (validity, null_count) =
                slice_validity_with_offset(buf_ptr(0), offset, len, null_hint, owner)?;
            let vp = values_ptr("Dictionary")?;
            let values = if len == 0 {
                Buffer64::empty()
            } else {
                unsafe { Buffer64::from_foreign(vp.add(offset * width), len * width, owner.clone()) }
            };
            // The dictionary is a separate array: the parent slice does not apply to it.
            let dict = unsafe { &*arr.dictionary };
            let dict_len = usize::try_from(dict.length).map_err(|_| "negative dictionary length")?;
            let dict_col = unsafe { import_column_ref(dict, value_type, owner, 0, dict_len)? };
            Column {
                data_type: data_type.clone(),
                len,
                null_count,
                validity,
                offsets: None,
                values,
                dictionary: Some(Box::new(dict_col)),
            }
        }
        other => {
            let width = other
                .byte_width()
                .ok_or_else(|| format!("unsupported DataType in import_column: {other:?}"))?;
            need_bufs(2, "primitive")?;
            let (validity, null_count) =
                slice_validity_with_offset(buf_ptr(0), offset, len, null_hint, owner)?;
            let vp = values_ptr("primitive")?;
            let values = if len == 0 || width == 0 {
                Buffer64::empty()
            } else {
                unsafe { Buffer64::from_foreign(vp.add(offset * width), len * width, owner.clone()) }
            };
            Column {
                data_type: other.clone(),
                len,
                null_count,
                validity,
                offsets: None,
                values,
                dictionary: None,
            }
        }
    };
    col.validate()?;
    Ok(col)
}

/// Take ownership of a C `ArrowArray` + `&ArrowSchema` and import as a zero-copy [`Column`].
///
/// The C `ArrowArray::release` callback is invoked automatically once all returned [`Buffer64`] handles drop.
///
/// # Safety
/// `array` and `schema` must be valid, unreleased Arrow C Data Interface structs describing a single column.
pub unsafe fn import_column(array: ArrowArray, schema: &ArrowSchema) -> Result<Column, String> {
    let field = unsafe { import_field(schema)? };
    let len = usize::try_from(array.length).map_err(|_| "negative ArrowArray.length")?;
    let keeper = Arc::new(ForeignArrayKeeper(array));
    let owner_dyn: Arc<dyn Send + Sync> = keeper.clone();
    unsafe { import_column_ref(&keeper.0, &field.data_type, &owner_dyn, 0, len) }
}

/// Take ownership of a top-level Struct `ArrowArray` + `&ArrowSchema` and import as a zero-copy [`RecordBatch`].
///
/// # Safety
/// `array` and `schema` must be valid, unreleased top-level Struct (`"+s"`) Arrow C Data Interface structs.
pub unsafe fn import_record_batch(
    array: ArrowArray,
    schema: &ArrowSchema,
) -> Result<RecordBatch, String> {
    let rust_schema = unsafe { import_schema(schema)? };
    import_record_batch_with_schema(array, rust_schema)
}

/// Take ownership of a top-level Struct `ArrowArray` with an already-imported [`Schema`].
///
/// # Safety
/// `array` must be a valid, unreleased top-level Struct `ArrowArray` matching `rust_schema`.
pub unsafe fn import_record_batch_with_schema(
    array: ArrowArray,
    rust_schema: Schema,
) -> Result<RecordBatch, String> {
    if array.is_released() {
        return Err("cannot import released RecordBatch ArrowArray".into());
    }
    let num_rows = usize::try_from(array.length).map_err(|_| "negative RecordBatch length")?;
    let struct_offset =
        usize::try_from(array.offset).map_err(|_| "negative RecordBatch offset")?;
    let n_children = usize::try_from(array.n_children).map_err(|_| "negative n_children")?;
    if array.null_count > 0 {
        return Err("top-level struct ArrowArray with null rows cannot be a RecordBatch".into());
    }
    if n_children > 0 && array.children.is_null() {
        return Err(format!(
            "RecordBatch ArrowArray has {n_children} children but a null children pointer"
        ));
    }
    if n_children != rust_schema.fields.len() {
        return Err(format!(
            "RecordBatch n_children ({n_children}) != schema fields ({})",
            rust_schema.fields.len()
        ));
    }
    // Keep the parent ArrowArray alive in a shared Arc so C's parent `release` callback only fires
    // when every column's zero-copy Buffer64 has been dropped!
    struct BatchKeeper(ArrowArray);
    unsafe impl Send for BatchKeeper {}
    unsafe impl Sync for BatchKeeper {}

    let keeper = Arc::new(BatchKeeper(array));
    let owner_dyn: Arc<dyn Send + Sync> = keeper.clone();
    let mut columns = Vec::with_capacity(n_children);
    for (i, field) in rust_schema.fields.iter().enumerate() {
        let ch_ptr = unsafe { *keeper.0.children.add(i) };
        if ch_ptr.is_null() {
            return Err(format!("null child ArrowArray at column {i}"));
        }
        let col = unsafe {
            import_column_ref(&*ch_ptr, &field.data_type, &owner_dyn, struct_offset, num_rows)
        }
        .map_err(|e| format!("column {i} (`{}`): {e}", field.name))?;
        columns.push(col);
    }
    Ok(RecordBatch {
        schema: rust_schema,
        num_rows,
        columns,
    })
}

/// Consume a C [`ArrowArrayStream`] into `(Schema, Vec<RecordBatch>)` with zero-copy buffer sharing.
///
/// # Safety
/// `stream` must be a valid, unreleased `ArrowArrayStream`.
pub unsafe fn import_array_stream(
    mut stream: ArrowArrayStream,
) -> Result<(Schema, Vec<RecordBatch>), String> {
    let get_schema = stream
        .get_schema
        .ok_or_else(|| "ArrowArrayStream has null get_schema".to_string())?;
    if stream.get_next.is_none() {
        return Err("ArrowArrayStream has null get_next".into());
    }

    let mut raw_schema = ArrowSchema::empty();
    let rc = unsafe { get_schema(&mut stream, &mut raw_schema) };
    if rc != 0 {
        return Err(stream_err_msg(&mut stream, rc, "get_schema"));
    }
    let schema = unsafe { import_schema(&raw_schema)? };

    let mut batches = Vec::new();
    while let Some(batch) = unsafe { stream_next_batch(&mut stream, &schema)? } {
        batches.push(batch);
    }
    Ok((schema, batches))
}

/// Pull the next batch of a stream whose schema is `schema`; `Ok(None)` at end of stream.
///
/// # Safety
/// `stream` must be a valid, unreleased `ArrowArrayStream` that yields batches of `schema`.
pub(crate) unsafe fn stream_next_batch(
    stream: &mut ArrowArrayStream,
    schema: &Schema,
) -> Result<Option<RecordBatch>, String> {
    let get_next = stream
        .get_next
        .ok_or_else(|| "ArrowArrayStream has null get_next".to_string())?;
    let mut raw_arr = ArrowArray::empty();
    let rc = unsafe { get_next(stream, &mut raw_arr) };
    if rc != 0 {
        return Err(stream_err_msg(stream, rc, "get_next"));
    }
    if raw_arr.is_released() {
        return Ok(None);
    }
    unsafe { import_record_batch_with_schema(raw_arr, schema.clone()) }.map(Some)
}

/// Error text from a stream's `get_last_error`, with the call's return code.
pub(crate) fn stream_err_msg(stream: &mut ArrowArrayStream, rc: c_int, op: &str) -> String {
    if let Some(get_err) = stream.get_last_error {
        let p = unsafe { get_err(stream) };
        if !p.is_null() {
            let s = unsafe { CStr::from_ptr(p) }.to_string_lossy();
            return format!("ArrowArrayStream::{op} failed (code {rc}): {s}");
        }
    }
    format!("ArrowArrayStream::{op} failed (code {rc})")
}
