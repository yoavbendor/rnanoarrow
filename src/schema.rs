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

    /// Fixed byte width of each physical value buffer slot (`None` for variable-width / bool / null,
    /// and for a negative `FixedSizeBinary` width).
    pub fn byte_width(&self) -> Option<usize> {
        match self {
            DataType::Int8 | DataType::UInt8 => Some(1),
            DataType::Int16 | DataType::UInt16 => Some(2),
            DataType::Int32 | DataType::UInt32 | DataType::Float32 => Some(4),
            DataType::Int64 | DataType::UInt64 | DataType::Float64 => Some(8),
            DataType::FixedSizeBinary(w) => usize::try_from(*w).ok(),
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
        let k = std::str::from_utf8(kbytes)
            .map_err(|e| format!("invalid UTF-8 in metadata key: {e}"))?;
        let v = std::str::from_utf8(vbytes)
            .map_err(|e| format!("invalid UTF-8 in metadata value: {e}"))?;
        out.push((k.to_string(), v.to_string()));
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

    /// Check that the buffers are consistent with `data_type`, `len` and `null_count`.
    ///
    /// The fields of `Column` are public, so a hand-built column can describe buffers that are
    /// too short, offsets that point past the data, or dictionary indices past the dictionary.
    /// Safe Rust accessors only panic on those, but a C consumer would read out of bounds, so
    /// every boundary that hands a column to C or receives one from outside calls this:
    /// [`RecordBatch::try_new`], the IPC reader and writer, and the C Data export and import.
    ///
    /// The check is "full" in C nanoarrow terms: every offset and every non-null dictionary
    /// index is visited (`O(len)`). UTF-8 validity of `Utf8` payloads is not checked.
    pub fn validate(&self) -> Result<(), String> {
        let len = self.len;
        if self.null_count > len {
            return Err(format!("null_count {} exceeds length {len}", self.null_count));
        }
        if matches!(self.data_type, DataType::Null) {
            if self.null_count != len {
                return Err("Null column must have null_count == length".into());
            }
            return Ok(());
        }
        let bitmap_bytes = len.div_ceil(8);
        match &self.validity {
            Some(v) => {
                if v.len() < bitmap_bytes {
                    return Err(format!(
                        "validity bitmap has {} bytes, need {bitmap_bytes} for {len} rows",
                        v.len()
                    ));
                }
            }
            None if self.null_count > 0 => {
                return Err(format!(
                    "null_count is {} but there is no validity bitmap",
                    self.null_count
                ));
            }
            None => {}
        }
        if self.dictionary.is_some() && !matches!(self.data_type, DataType::Dictionary { .. }) {
            return Err("dictionary attached to a non-dictionary column".into());
        }
        if self.offsets.is_some()
            && !matches!(
                self.data_type,
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary
            )
        {
            return Err(format!("offsets buffer attached to {:?} column", self.data_type));
        }
        match &self.data_type {
            DataType::Null => unreachable!(),
            DataType::Bool => {
                if self.values.len() < bitmap_bytes {
                    return Err(format!(
                        "Bool values bitmap has {} bytes, need {bitmap_bytes}",
                        self.values.len()
                    ));
                }
            }
            DataType::Utf8 | DataType::Binary => {
                self.validate_offsets::<i32>(4)?;
            }
            DataType::LargeUtf8 | DataType::LargeBinary => {
                self.validate_offsets::<i64>(8)?;
            }
            DataType::FixedSizeBinary(w) => {
                let w = usize::try_from(*w)
                    .map_err(|_| format!("negative FixedSizeBinary width {w}"))?;
                self.validate_fixed(w, 1)?;
            }
            DataType::Dictionary {
                index_type,
                value_type,
                ..
            } => {
                let width = match index_type.as_ref() {
                    DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::UInt8
                    | DataType::UInt16
                    | DataType::UInt32
                    | DataType::UInt64 => index_type.byte_width().unwrap(),
                    other => return Err(format!("dictionary index type {other:?} is not an integer")),
                };
                self.validate_fixed(width, width)?;
                let dict = self
                    .dictionary
                    .as_ref()
                    .ok_or("Dictionary column has no dictionary values")?;
                if dict.data_type != **value_type {
                    return Err(format!(
                        "dictionary values are {:?}, data type says {:?}",
                        dict.data_type, value_type
                    ));
                }
                dict.validate().map_err(|e| format!("dictionary values: {e}"))?;
                let dlen = dict.len as u64;
                for row in 0..len {
                    if !self.is_valid(row) {
                        continue;
                    }
                    let ok = match self.index_at(index_type, row) {
                        Some(i) => i >= 0 && (i as u64) < dlen,
                        None => false,
                    };
                    if !ok {
                        return Err(format!(
                            "dictionary index at row {row} is outside the {dlen}-entry dictionary"
                        ));
                    }
                }
            }
            other => {
                let width = other.byte_width().expect("primitive types have a width");
                self.validate_fixed(width, width)?;
            }
        }
        Ok(())
    }

    fn validate_fixed(&self, width: usize, align: usize) -> Result<(), String> {
        let need = self
            .len
            .checked_mul(width)
            .ok_or("fixed-width buffer size overflows usize")?;
        if self.values.len() < need {
            return Err(format!(
                "values buffer has {} bytes, need {need} for {} x {width}-byte values",
                self.values.len(),
                self.len
            ));
        }
        if need > 0 && (self.values.as_ptr() as usize) % align != 0 {
            return Err(format!("values buffer is not {align}-byte aligned"));
        }
        Ok(())
    }

    fn validate_offsets<O>(&self, width: usize) -> Result<(), String>
    where
        O: ArrowPrimitive + Into<i64>,
    {
        let offs = self
            .offsets
            .as_ref()
            .ok_or("variable-width column has no offsets buffer")?;
        if self.len == 0 && offs.is_empty() {
            return Ok(());
        }
        let need = (self.len + 1)
            .checked_mul(width)
            .ok_or("offsets buffer size overflows usize")?;
        if offs.len() < need {
            return Err(format!(
                "offsets buffer has {} bytes, need {need} for {} rows",
                offs.len(),
                self.len
            ));
        }
        if (offs.as_ptr() as usize) % width != 0 {
            return Err(format!("offsets buffer is not {width}-byte aligned"));
        }
        let exact = offs.slice_bytes(0, need);
        let o = exact.as_typed::<O>();
        let mut prev: i64 = o[0].into();
        if prev < 0 {
            return Err(format!("first offset {prev} is negative"));
        }
        for (i, x) in o.iter().enumerate().skip(1) {
            let x: i64 = (*x).into();
            if x < prev {
                return Err(format!("offsets decrease at row {}: {prev} -> {x}", i - 1));
            }
            prev = x;
        }
        if prev as u64 > self.values.len() as u64 {
            return Err(format!(
                "last offset {prev} is past the end of the {}-byte data buffer",
                self.values.len()
            ));
        }
        Ok(())
    }

    /// Dictionary index at `row` as `i64` (`None` if it does not fit, i.e. a `u64` above `i64::MAX`).
    /// Reads the bytes directly, so it works on any buffer of at least `(row + 1) * width` bytes.
    fn index_at(&self, index_type: &DataType, row: usize) -> Option<i64> {
        let w = index_type.byte_width()?;
        let b = self.values.as_bytes().get(row * w..(row + 1) * w)?;
        let mut le = [0u8; 8];
        le[..w].copy_from_slice(b);
        let signed = matches!(
            index_type,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
        );
        let raw = u64::from_le_bytes(le);
        Some(if signed {
            let shift = 64 - 8 * w as u32;
            ((raw << shift) as i64) >> shift
        } else {
            i64::try_from(raw).ok()?
        })
    }

    /// Shrink fixed-width values and offsets buffers to exactly what `len` rows use (zero copy),
    /// so typed views have exactly `len` (or `len + 1`) elements. Call after [`Column::validate`].
    pub(crate) fn trim_to_len(&mut self) {
        let len = self.len;
        let fixed = match &self.data_type {
            DataType::Null | DataType::Bool => None,
            DataType::Utf8 | DataType::Binary => {
                if let Some(o) = &self.offsets {
                    if !o.is_empty() {
                        self.offsets = Some(o.slice_bytes(0, (len + 1) * 4));
                    }
                }
                None
            }
            DataType::LargeUtf8 | DataType::LargeBinary => {
                if let Some(o) = &self.offsets {
                    if !o.is_empty() {
                        self.offsets = Some(o.slice_bytes(0, (len + 1) * 8));
                    }
                }
                None
            }
            other => other.byte_width(),
        };
        if let Some(w) = fixed {
            self.values = self.values.slice_bytes(0, len * w);
        }
        if let Some(d) = self.dictionary.as_mut() {
            d.trim_to_len();
        }
    }

    /// True when both columns hold the same bytes for the same logical layout.
    ///
    /// Used by the IPC writer to decide whether a dictionary changed. A `false` for columns that
    /// differ only in padding or in the payload of null slots just costs a redundant
    /// replacement dictionary, never a wrong decode.
    pub fn same_content(&self, other: &Column) -> bool {
        if self.data_type != other.data_type
            || self.len != other.len
            || self.null_count != other.null_count
        {
            return false;
        }
        let bits_eq = |a: &[u8], b: &[u8], n: usize| (0..n).all(|i| bitmap_get(a, i) == bitmap_get(b, i));
        match (&self.validity, &other.validity) {
            (Some(a), Some(b)) => {
                if !bits_eq(a, b, self.len) {
                    return false;
                }
            }
            (None, None) => {}
            _ => return self.null_count == 0 && other.null_count == 0 && self.same_values(other),
        }
        self.same_values(other)
    }

    fn same_values(&self, other: &Column) -> bool {
        let same_buf = |a: &Buffer64, b: &Buffer64| {
            (a.as_ptr() == b.as_ptr() && a.len() == b.len()) || a.as_bytes() == b.as_bytes()
        };
        match &self.data_type {
            DataType::Null => true,
            DataType::Bool => (0..self.len).all(|i| {
                bitmap_get(self.values.as_bytes(), i) == bitmap_get(other.values.as_bytes(), i)
            }),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {
                match (&self.offsets, &other.offsets) {
                    (Some(a), Some(b)) => same_buf(a, b) && same_buf(&self.values, &other.values),
                    (None, None) => same_buf(&self.values, &other.values),
                    _ => false,
                }
            }
            DataType::Dictionary { .. } => {
                same_buf(&self.values, &other.values)
                    && match (&self.dictionary, &other.dictionary) {
                        (Some(a), Some(b)) => a.same_content(b),
                        (None, None) => true,
                        _ => false,
                    }
            }
            _ => same_buf(&self.values, &other.values),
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
    /// Build a batch, checking column count, lengths, types and every column's buffers
    /// (see [`Column::validate`]).
    pub fn try_new(schema: Schema, columns: Vec<Column>) -> Result<Self, String> {
        let num_rows = columns.first().map(|c| c.len).unwrap_or(0);
        let batch = Self {
            schema,
            num_rows,
            columns,
        };
        batch.validate()?;
        Ok(batch)
    }

    /// Re-run the checks of [`RecordBatch::try_new`] (for batches built with a struct literal).
    pub fn validate(&self) -> Result<(), String> {
        if self.schema.fields.len() != self.columns.len() {
            return Err(format!(
                "schema has {} fields, got {} columns",
                self.schema.fields.len(),
                self.columns.len()
            ));
        }
        for (i, (field, col)) in self.schema.fields.iter().zip(self.columns.iter()).enumerate() {
            if col.len != self.num_rows {
                return Err(format!(
                    "column {i} (`{}`) has length {}, expected {}",
                    field.name, col.len, self.num_rows
                ));
            }
            if field.data_type != col.data_type {
                return Err(format!(
                    "column {i} (`{}`) type mismatch: schema {:?} vs column {:?}",
                    field.name, field.data_type, col.data_type
                ));
            }
            col.validate()
                .map_err(|e| format!("column {i} (`{}`): {e}", field.name))?;
        }
        Ok(())
    }

    pub fn column_by_name(&self, name: &str) -> Option<&Column> {
        let idx = self.schema.index_of(name)?;
        self.columns.get(idx)
    }
}
