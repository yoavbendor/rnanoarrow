// Licensed under the Apache License, Version 2.0.

//! Minimal Arrow schema, data types, columns, builders, and record batches.

use crate::buffer::{bitmap_get, ArrowPrimitive, BitmapBuilder, Buffer64, Vec64};

/// Supported physical & logical Arrow data types (mirroring C `nanoarrow` format strings).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataType {
    Null,
    Bool,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float32,
    Float64,
    Utf8,
    LargeUtf8,
    Binary,
    LargeBinary,
    FixedSizeBinary(i32),
    /// Dictionary-encoded column (`index_type` must be an integer type; `value_type` is typically `Utf8`/`Binary`).
    Dictionary {
        index_type: Box<DataType>,
        value_type: Box<DataType>,
        ordered: bool,
    },
}

impl DataType {
    /// Arrow C Data Interface format string for this type (for `Dictionary`, returns the *index* format string).
    pub fn c_format(&self) -> String {
        match self {
            DataType::Null => "n".to_string(),
            DataType::Bool => "b".to_string(),
            DataType::Int8 => "c".to_string(),
            DataType::Int16 => "s".to_string(),
            DataType::Int32 => "i".to_string(),
            DataType::Int64 => "l".to_string(),
            DataType::UInt8 => "C".to_string(),
            DataType::UInt16 => "S".to_string(),
            DataType::UInt32 => "I".to_string(),
            DataType::UInt64 => "L".to_string(),
            DataType::Float32 => "f".to_string(),
            DataType::Float64 => "g".to_string(),
            DataType::Utf8 => "u".to_string(),
            DataType::LargeUtf8 => "U".to_string(),
            DataType::Binary => "z".to_string(),
            DataType::LargeBinary => "Z".to_string(),
            DataType::FixedSizeBinary(w) => format!("w:{w}"),
            DataType::Dictionary { index_type, .. } => index_type.c_format(),
        }
    }

    /// Parse an Arrow C Data Interface format string.
    pub fn from_c_format(fmt: &str) -> Result<Self, String> {
        match fmt {
            "n" => Ok(DataType::Null),
            "b" => Ok(DataType::Bool),
            "c" => Ok(DataType::Int8),
            "s" => Ok(DataType::Int16),
            "i" => Ok(DataType::Int32),
            "l" => Ok(DataType::Int64),
            "C" => Ok(DataType::UInt8),
            "S" => Ok(DataType::UInt16),
            "I" => Ok(DataType::UInt32),
            "L" => Ok(DataType::UInt64),
            "f" => Ok(DataType::Float32),
            "g" => Ok(DataType::Float64),
            "u" => Ok(DataType::Utf8),
            "U" => Ok(DataType::LargeUtf8),
            "z" => Ok(DataType::Binary),
            "Z" => Ok(DataType::LargeBinary),
            other => {
                if let Some(rest) = other.strip_prefix("w:") {
                    let w: i32 = rest
                        .parse()
                        .map_err(|_| format!("invalid FixedSizeBinary width in `{other}`"))?;
                    if w < 0 {
                        return Err(format!("negative FixedSizeBinary width in `{other}`"));
                    }
                    Ok(DataType::FixedSizeBinary(w))
                } else {
                    Err(format!("unsupported Arrow C format `{other}`"))
                }
            }
        }
    }

    /// Fixed byte width of each physical value buffer slot (`None` for variable-width / bool / null).
    pub fn byte_width(&self) -> Option<usize> {
        match self {
            DataType::Int8 | DataType::UInt8 => Some(1),
            DataType::Int16 | DataType::UInt16 => Some(2),
            DataType::Int32 | DataType::UInt32 | DataType::Float32 => Some(4),
            DataType::Int64 | DataType::UInt64 | DataType::Float64 => Some(8),
            DataType::FixedSizeBinary(w) => Some(*w as usize),
            DataType::Dictionary { index_type, .. } => index_type.byte_width(),
            _ => None,
        }
    }
}

/// One field in an Arrow [`Schema`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Field {
    pub name: String,
    pub data_type: DataType,
    pub nullable: bool,
    pub metadata: Vec<(String, String)>,
}

impl Field {
    pub fn new(name: impl Into<String>, data_type: DataType, nullable: bool) -> Self {
        Self {
            name: name.into(),
            data_type,
            nullable,
            metadata: Vec::new(),
        }
    }

    pub fn with_metadata(mut self, metadata: Vec<(String, String)>) -> Self {
        self.metadata = metadata;
        self
    }
}

/// Schema of a [`RecordBatch`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Schema {
    pub fields: Vec<Field>,
    pub metadata: Vec<(String, String)>,
}

impl Schema {
    pub fn new(fields: Vec<Field>) -> Self {
        Self {
            fields,
            metadata: Vec::new(),
        }
    }

    pub fn with_metadata(mut self, metadata: Vec<(String, String)>) -> Self {
        self.metadata = metadata;
        self
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|f| f.name == name)
    }
}

/// Encode Arrow C Data Interface metadata blob:
/// `i32 num_pairs`, followed by `(i32 key_len, key_bytes, i32 val_len, val_bytes)*`.
pub fn encode_c_metadata(pairs: &[(String, String)]) -> Option<Vec<u8>> {
    if pairs.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(pairs.len() as i32).to_ne_bytes());
    for (k, v) in pairs {
        out.extend_from_slice(&(k.len() as i32).to_ne_bytes());
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(&(v.len() as i32).to_ne_bytes());
        out.extend_from_slice(v.as_bytes());
    }
    Some(out)
}

/// Decode Arrow C Data Interface metadata blob starting at a raw `*const c_char`.
///
/// # Safety
/// `ptr` must either be null or point to a valid Arrow C metadata byte sequence.
pub unsafe fn decode_c_metadata(ptr: *const std::ffi::c_char) -> Result<Vec<(String, String)>, String> {
    if ptr.is_null() {
        return Ok(Vec::new());
    }
    let base = ptr as *const u8;
    let mut off = 0usize;
    let read_i32 = |o: &mut usize| -> i32 {
        let bytes = unsafe { std::slice::from_raw_parts(base.add(*o), 4) };
        *o += 4;
        i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    };
    let n = read_i32(&mut off);
    if n < 0 {
        return Err(format!("negative metadata pair count {n}"));
    }
    let mut out = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let klen = read_i32(&mut off);
        if klen < 0 {
            return Err("negative metadata key length".into());
        }
        let kbytes = unsafe { std::slice::from_raw_parts(base.add(off), klen as usize) };
        off += klen as usize;
        let vlen = read_i32(&mut off);
        if vlen < 0 {
            return Err("negative metadata value length".into());
        }
        let vbytes = unsafe { std::slice::from_raw_parts(base.add(off), vlen as usize) };
        off += vlen as usize;
        let k = String::from_utf8_lossy(kbytes).into_owned();
        let v = String::from_utf8_lossy(vbytes).into_owned();
        out.push((k, v));
    }
    Ok(out)
}

/// An immutable Arrow column array (physical buffers matching the Arrow Columnar Specification).
#[derive(Debug, Clone)]
pub struct Column {
    pub data_type: DataType,
    pub len: usize,
    pub null_count: usize,
    /// Buffer 0: optional LSB-first validity bitmap (`None` when `null_count == 0`).
    pub validity: Option<Buffer64>,
    /// Buffer 1 for variable-width types (`i32` offsets for `Utf8`/`Binary`, `i64` for `Large*`).
    pub offsets: Option<Buffer64>,
    /// Buffer 1 for fixed-width / `Bool`, or Buffer 2 for variable-width types.
    pub values: Buffer64,
    /// Optional dictionary values array when `data_type` is `DataType::Dictionary`.
    pub dictionary: Option<Box<Column>>,
}

impl Column {
    pub fn new_null(len: usize) -> Self {
        Self {
            data_type: DataType::Null,
            len,
            null_count: len,
            validity: None,
            offsets: None,
            values: Buffer64::empty(),
            dictionary: None,
        }
    }

    /// Construct a non-null primitive column directly from a [`Buffer64`] with zero copy.
    pub fn from_primitive_buffer(data_type: DataType, len: usize, values: Buffer64) -> Self {
        let width = data_type
            .byte_width()
            .expect("from_primitive_buffer requires fixed-width primitive DataType");
        assert_eq!(values.len(), len * width);
        Self {
            data_type,
            len,
            null_count: 0,
            validity: None,
            offsets: None,
            values,
            dictionary: None,
        }
    }

    /// Construct a non-null primitive column by copying a slice into a 64-byte aligned buffer.
    pub fn from_slice<T: ArrowPrimitive>(data_type: DataType, slice: &[T]) -> Self {
        Self::from_primitive_buffer(data_type, slice.len(), Buffer64::from_slice(slice))
    }

    /// Construct a nullable primitive column.
    pub fn from_nullable_primitive<T: ArrowPrimitive>(
        data_type: DataType,
        items: &[Option<T>],
    ) -> Self {
        let mut vals = Vec64::<T>::with_capacity(items.len());
        let mut bm = BitmapBuilder::with_capacity(items.len());
        for item in items {
            match item {
                Some(v) => {
                    vals.push(*v);
                    bm.push(true);
                }
                None => {
                    vals.push(T::default());
                    bm.push(false);
                }
            }
        }
        let (val_buf, null_count) = bm.finish();
        Self {
            data_type,
            len: items.len(),
            null_count,
            validity: (null_count > 0).then_some(val_buf),
            offsets: None,
            values: vals.into_buffer(),
            dictionary: None,
        }
    }

    /// Construct a `Bool` column from a slice of booleans.
    pub fn from_bools(items: &[bool]) -> Self {
        let mut bm = BitmapBuilder::with_capacity(items.len());
        for &b in items {
            bm.push(b);
        }
        let (buf, _) = bm.finish();
        Self {
            data_type: DataType::Bool,
            len: items.len(),
            null_count: 0,
            validity: None,
            offsets: None,
            values: buf,
            dictionary: None,
        }
    }

    /// Construct a non-null `Utf8` column from string slices.
    pub fn from_strs<S: AsRef<str>>(items: &[S]) -> Self {
        let mut b = Utf8Builder::with_capacity(items.len(), items.len() * 8);
        for s in items {
            b.push(Some(s.as_ref()));
        }
        b.finish()
    }

    /// Construct a nullable `Utf8` column.
    pub fn from_opt_strs<S: AsRef<str>>(items: &[Option<S>]) -> Self {
        let mut b = Utf8Builder::with_capacity(items.len(), items.len() * 8);
        for s in items {
            b.push(s.as_ref().map(|x| x.as_ref()));
        }
        b.finish()
    }

    /// Construct a dictionary-encoded column from an integer indices buffer and a dictionary `Column`.
    pub fn from_dictionary(
        index_type: DataType,
        len: usize,
        validity: Option<Buffer64>,
        null_count: usize,
        indices: Buffer64,
        dictionary: Column,
        ordered: bool,
    ) -> Self {
        let width = index_type
            .byte_width()
            .expect("dictionary index_type must be an integer type");
        assert_eq!(indices.len(), len * width);
        let value_type = dictionary.data_type.clone();
        Self {
            data_type: DataType::Dictionary {
                index_type: Box::new(index_type),
                value_type: Box::new(value_type),
                ordered,
            },
            len,
            null_count,
            validity,
            offsets: None,
            values: indices,
            dictionary: Some(Box::new(dictionary)),
        }
    }

    #[inline]
    pub fn is_valid(&self, row: usize) -> bool {
        assert!(row < self.len);
        match &self.validity {
            Some(bm) => bitmap_get(bm.as_bytes(), row),
            None => !matches!(self.data_type, DataType::Null),
        }
    }

    #[inline]
    pub fn values_typed<T: ArrowPrimitive>(&self) -> &[T] {
        self.values.as_typed::<T>()
    }

    #[inline]
    pub fn bool_at(&self, row: usize) -> Option<bool> {
        if !self.is_valid(row) {
            return None;
        }
        Some(bitmap_get(self.values.as_bytes(), row))
    }

    pub fn str_at(&self, row: usize) -> Option<&str> {
        if !self.is_valid(row) {
            return None;
        }
        match &self.data_type {
            DataType::Utf8 => {
                let offs = self.offsets.as_ref()?.as_typed::<i32>();
                let start = offs[row] as usize;
                let end = offs[row + 1] as usize;
                std::str::from_utf8(&self.values.as_bytes()[start..end]).ok()
            }
            DataType::LargeUtf8 => {
                let offs = self.offsets.as_ref()?.as_typed::<i64>();
                let start = offs[row] as usize;
                let end = offs[row + 1] as usize;
                std::str::from_utf8(&self.values.as_bytes()[start..end]).ok()
            }
            DataType::Dictionary { index_type, .. } => {
                let dict = self.dictionary.as_ref()?;
                let idx: usize = match index_type.as_ref() {
                    DataType::UInt8 => self.values_typed::<u8>()[row] as usize,
                    DataType::Int8 => self.values_typed::<i8>()[row] as usize,
                    DataType::UInt16 => self.values_typed::<u16>()[row] as usize,
                    DataType::Int16 => self.values_typed::<i16>()[row] as usize,
                    DataType::UInt32 => self.values_typed::<u32>()[row] as usize,
                    DataType::Int32 => self.values_typed::<i32>()[row] as usize,
                    DataType::UInt64 => self.values_typed::<u64>()[row] as usize,
                    DataType::Int64 => self.values_typed::<i64>()[row] as usize,
                    _ => return None,
                };
                dict.str_at(idx)
            }
            _ => None,
        }
    }
}

/// Fast zero-copy `Utf8` column builder (`i32` offsets + contiguous UTF-8 bytes).
pub struct Utf8Builder {
    offsets: Vec64<i32>,
    data: Vec64<u8>,
    validity: BitmapBuilder,
    has_nulls: bool,
}

impl Default for Utf8Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Utf8Builder {
    pub fn new() -> Self {
        Self::with_capacity(0, 0)
    }

    pub fn with_capacity(rows: usize, byte_cap: usize) -> Self {
        let mut offsets = Vec64::with_capacity(rows + 1);
        offsets.push(0);
        Self {
            offsets,
            data: Vec64::with_capacity(byte_cap),
            validity: BitmapBuilder::with_capacity(rows),
            has_nulls: false,
        }
    }

    #[inline]
    pub fn push(&mut self, val: Option<&str>) {
        match val {
            Some(s) => {
                self.data.extend_from_slice(s.as_bytes());
                let next = i32::try_from(self.data.len()).expect("Utf8 column exceeds 2 GiB; use LargeUtf8");
                self.offsets.push(next);
                self.validity.push(true);
            }
            None => {
                self.has_nulls = true;
                let cur = *self.offsets.as_slice().last().unwrap_or(&0);
                self.offsets.push(cur);
                self.validity.push(false);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.validity.len()
    }

    pub fn is_empty(&self) -> bool {
        self.validity.is_empty()
    }

    pub fn finish(self) -> Column {
        let len = self.validity.len();
        let (bm, null_count) = self.validity.finish();
        Column {
            data_type: DataType::Utf8,
            len,
            null_count,
            validity: (self.has_nulls && null_count > 0).then_some(bm),
            offsets: Some(self.offsets.into_buffer()),
            values: self.data.into_buffer(),
            dictionary: None,
        }
    }
}

/// A tabular Arrow `RecordBatch` (schema + equal-length columns).
#[derive(Debug, Clone)]
pub struct RecordBatch {
    pub schema: Schema,
    pub num_rows: usize,
    pub columns: Vec<Column>,
}

impl RecordBatch {
    pub fn try_new(schema: Schema, columns: Vec<Column>) -> Result<Self, String> {
        if schema.fields.len() != columns.len() {
            return Err(format!(
                "schema has {} fields, got {} columns",
                schema.fields.len(),
                columns.len()
            ));
        }
        let num_rows = columns.first().map(|c| c.len).unwrap_or(0);
        for (i, (field, col)) in schema.fields.iter().zip(columns.iter()).enumerate() {
            if col.len != num_rows {
                return Err(format!(
                    "column {i} (`{}`) has length {}, expected {num_rows}",
                    field.name, col.len
                ));
            }
            if field.data_type != col.data_type {
                return Err(format!(
                    "column {i} (`{}`) type mismatch: schema {:?} vs column {:?}",
                    field.name, field.data_type, col.data_type
                ));
            }
        }
        Ok(Self {
            schema,
            num_rows,
            columns,
        })
    }

    pub fn column_by_name(&self, name: &str) -> Option<&Column> {
        let idx = self.schema.index_of(name)?;
        self.columns.get(idx)
    }
}
