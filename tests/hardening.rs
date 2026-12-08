// Licensed under the Apache License, Version 2.0.

//! Error paths and edge cases: invalid columns, corrupt / truncated IPC streams, dictionary
//! replacement, non-zero offsets, `LargeUtf8`, and malformed C Data Interface structs.

use std::ffi::{c_char, c_void};

use rnanoarrow::{
    export_column, export_field, export_record_batch, import_column, import_field,
    import_record_batch, read_ipc_stream, write_ipc_stream, ArrowSchema, Buffer64, Column,
    DataType, Field, IpcStreamWriter, RecordBatch, Schema, Vec64,
};

fn dict_type(index: DataType) -> DataType {
    DataType::Dictionary {
        index_type: Box::new(index),
        value_type: Box::new(DataType::Utf8),
        ordered: false,
    }
}

fn dict_col(indices: &[Option<u16>], values: &[&str]) -> Column {
    let mut idx = Vec64::<u16>::with_capacity(indices.len());
    let mut bm = rnanoarrow::BitmapBuilder::with_capacity(indices.len());
    for i in indices {
        idx.push(i.unwrap_or(0));
        bm.push(i.is_some());
    }
    let (bits, nulls) = bm.finish();
    Column::from_dictionary(
        DataType::UInt16,
        indices.len(),
        (nulls > 0).then_some(bits),
        nulls,
        idx.into_buffer(),
        Column::from_strs(values),
        false,
    )
}

fn large_utf8(items: &[Option<&str>]) -> Column {
    let mut offs = Vec64::<i64>::with_capacity(items.len() + 1);
    let mut data = Vec64::<u8>::new();
    let mut bm = rnanoarrow::BitmapBuilder::with_capacity(items.len());
    offs.push(0);
    for s in items {
        if let Some(s) = s {
            data.extend_from_slice(s.as_bytes());
        }
        offs.push(data.len() as i64);
        bm.push(s.is_some());
    }
    let (bits, nulls) = bm.finish();
    Column {
        data_type: DataType::LargeUtf8,
        len: items.len(),
        null_count: nulls,
        validity: (nulls > 0).then_some(bits),
        offsets: Some(offs.into_buffer()),
        values: data.into_buffer(),
        dictionary: None,
    }
}

/// Every way a hand-built column can lie about its buffers.
fn invalid_columns() -> Vec<(&'static str, Column)> {
    let mut out = Vec::new();

    let mut c = Column::from_slice::<u32>(DataType::UInt32, &[1, 2, 3]);
    c.len = 4;
    out.push(("values buffer too short", c));

    let mut c = Column::from_strs(&["ab", "cd"]);
    c.values = Buffer64::from_bytes(b"abc");
    out.push(("last offset past data", c));

    let mut c = Column::from_strs(&["ab", "cd"]);
    c.offsets = Some(Buffer64::from_slice::<i32>(&[0, 3, 2]));
    out.push(("decreasing offsets", c));

    let mut c = Column::from_strs(&["ab", "cd"]);
    c.offsets = Some(Buffer64::from_slice::<i32>(&[0, 2]));
    out.push(("offsets buffer too short", c));

    let mut c = Column::from_strs(&["ab"]);
    c.offsets = None;
    out.push(("missing offsets", c));

    let mut c = Column::from_slice::<u8>(DataType::UInt8, &[1, 2]);
    c.null_count = 1;
    out.push(("null_count without bitmap", c));

    let mut c = Column::from_nullable_primitive::<u8>(DataType::UInt8, &[None; 20]);
    c.validity = Some(Buffer64::from_bytes(&[0]));
    out.push(("bitmap too short", c));

    let mut c = Column::from_slice::<u8>(DataType::UInt8, &[1]);
    c.null_count = 5;
    out.push(("null_count above length", c));

    let mut c = Column::from_bools(&[true; 20]);
    c.values = Buffer64::from_bytes(&[0xff]);
    out.push(("bool bitmap too short", c));

    out.push((
        "dictionary index out of range",
        dict_col(&[Some(0), Some(3)], &["a", "b"]),
    ));

    let mut c = dict_col(&[Some(0)], &["a"]);
    c.dictionary = None;
    out.push(("dictionary missing", c));

    let mut c = dict_col(&[Some(0)], &["a"]);
    c.dictionary = Some(Box::new(Column::from_slice::<u8>(DataType::UInt8, &[1])));
    out.push(("dictionary value type mismatch", c));

    let mut c = Column::from_primitive_buffer(DataType::UInt8, 4, Buffer64::from_bytes(b"ABCD"));
    c.data_type = DataType::FixedSizeBinary(-4);
    out.push(("negative FixedSizeBinary width", c));

    let mut c = large_utf8(&[Some("x"), Some("yz")]);
    c.offsets = Some(Buffer64::from_slice::<i64>(&[0, 1, 99]));
    out.push(("LargeUtf8 last offset past data", c));

    out
}

#[test]
fn invalid_columns_are_rejected_at_every_boundary() {
    for (what, col) in invalid_columns() {
        assert!(col.validate().is_err(), "validate accepted: {what}");

        let field = Field::new("c", col.data_type.clone(), true);
        let schema = Schema::new(vec![field]);
        assert!(
            RecordBatch::try_new(schema.clone(), vec![col.clone()]).is_err(),
            "try_new accepted: {what}"
        );
        assert!(
            export_column(&col).is_err(),
            "export_column accepted: {what}"
        );

        // A batch built with a struct literal skips try_new: export and IPC still refuse it.
        let batch = RecordBatch {
            schema: schema.clone(),
            num_rows: col.len,
            columns: vec![col.clone()],
        };
        assert!(
            export_record_batch(&batch).is_err(),
            "export_record_batch accepted: {what}"
        );
        let mut w = IpcStreamWriter::try_new(Vec::new(), &schema).unwrap();
        let err = w.write_batch(&batch).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{what}");
    }
}

#[test]
fn writer_rejects_batch_with_other_schema() {
    let s1 = Schema::new(vec![Field::new("a", DataType::UInt8, false)]);
    let s2 = Schema::new(vec![Field::new("a", DataType::UInt16, false)]);
    let b2 =
        RecordBatch::try_new(s2, vec![Column::from_slice::<u16>(DataType::UInt16, &[1])]).unwrap();
    let mut w = IpcStreamWriter::try_new(Vec::new(), &s1).unwrap();
    let err = w.write_batch(&b2).unwrap_err();
    assert!(err.to_string().contains("schema"), "{err}");
}

fn sample_stream() -> Vec<u8> {
    let schema = Schema::new(vec![
        Field::new("u", DataType::UInt32, false),
        Field::new("s", DataType::Utf8, true),
        Field::new("d", dict_type(DataType::UInt16), true),
        Field::new("l", DataType::LargeUtf8, true),
    ]);
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Column::from_slice::<u32>(DataType::UInt32, &[1, 2, 3]),
            Column::from_opt_strs(&[Some("a"), None, Some("ccc")]),
            dict_col(&[Some(1), None, Some(0)], &["x", "y"]),
            large_utf8(&[None, Some("lg"), Some("")]),
        ],
    )
    .unwrap();
    write_ipc_stream(Vec::new(), &schema, &[batch.clone(), batch]).unwrap()
}

#[test]
fn truncated_streams_error_or_stop_cleanly() {
    let bytes = sample_stream();
    let full = read_ipc_stream(&bytes).unwrap();
    assert_eq!(full.1.len(), 2);
    for cut in 0..bytes.len() {
        // Must never panic; a cut inside a message is an error, a cut between messages just
        // yields fewer batches (an IPC stream may end without the end-of-stream marker).
        if let Ok((_, batches)) = read_ipc_stream(&bytes[..cut]) {
            assert!(batches.len() <= 2);
            for b in &batches {
                b.validate().unwrap();
            }
        }
    }
}

#[test]
fn corrupted_streams_never_panic_or_yield_invalid_batches() {
    let bytes = sample_stream();
    // Deterministic xorshift so failures reproduce.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // RNANOARROW_FUZZ_ITERS raises the count for longer local runs.
    let iters: usize = std::env::var("RNANOARROW_FUZZ_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000);
    for _ in 0..iters {
        let mut b = bytes.clone();
        for _ in 0..(1 + next() % 4) {
            let pos = (next() as usize) % b.len();
            b[pos] = next() as u8;
        }
        if let Ok((_, batches)) = read_ipc_stream(&b) {
            for batch in &batches {
                batch
                    .validate()
                    .expect("reader returned a batch that fails validate()");
            }
        }
    }
}

#[test]
fn out_of_range_buffer_descriptor_is_an_error() {
    // 4000 one-byte values -> a Buffer of length 4000 (0x0FA0) that is easy to find and patch.
    let schema = Schema::new(vec![Field::new("v", DataType::UInt8, false)]);
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Column::from_slice::<u8>(DataType::UInt8, &vec![9u8; 4000])],
    )
    .unwrap();
    let mut bytes = write_ipc_stream(Vec::new(), &schema, &[batch]).unwrap();
    // Buffers vector: [(0, 0) validity, (0, 4000) values] -> 24 zero bytes then 4000.
    let mut needle = vec![0u8; 24];
    needle.extend_from_slice(&4000i64.to_le_bytes());
    let pos = bytes
        .windows(32)
        .position(|w| w == needle.as_slice())
        .expect("buffer descriptor in metadata")
        + 24;
    bytes[pos..pos + 8].copy_from_slice(&1_000_000i64.to_le_bytes());
    let err = read_ipc_stream(&bytes).unwrap_err();
    assert!(err.contains("exceeds message body"), "{err}");
}

#[test]
fn garbage_input_is_an_error() {
    assert!(read_ipc_stream(&[]).is_err());
    assert!(read_ipc_stream(&[0xff, 0xff, 0xff, 0xff, 0x10, 0, 0, 0]).is_err());
    let mut junk = vec![0xffu8, 0xff, 0xff, 0xff, 64, 0, 0, 0];
    junk.extend(std::iter::repeat(0xAB).take(64));
    assert!(read_ipc_stream(&junk).is_err());
    // A forged vector length of ~4 G entries must not try to allocate.
    let mut big = vec![0xffu8, 0xff, 0xff, 0xff, 32, 0, 0, 0];
    big.extend_from_slice(&[4, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]);
    big.extend(std::iter::repeat(0xff).take(24));
    assert!(read_ipc_stream(&big).is_err());
}

#[test]
fn changed_dictionary_is_written_as_replacement() {
    let schema = Schema::new(vec![Field::new("d", dict_type(DataType::UInt16), true)]);
    let b1 = RecordBatch::try_new(
        schema.clone(),
        vec![dict_col(&[Some(0), Some(1)], &["a", "b"])],
    )
    .unwrap();
    let b2 = RecordBatch::try_new(
        schema.clone(),
        vec![dict_col(&[Some(2), None, Some(0)], &["p", "q", "r"])],
    )
    .unwrap();
    let b3 = b2.clone();
    let bytes = write_ipc_stream(Vec::new(), &schema, &[b1, b2, b3]).unwrap();
    let (_, batches) = read_ipc_stream(&bytes).unwrap();
    let col = |i: usize| -> Vec<Option<String>> {
        let c = &batches[i].columns[0];
        (0..c.len)
            .map(|r| c.str_at(r).map(str::to_string))
            .collect()
    };
    assert_eq!(col(0), vec![Some("a".into()), Some("b".into())]);
    assert_eq!(col(1), vec![Some("r".into()), None, Some("p".into())]);
    assert_eq!(col(2), col(1));

    // Unchanged dictionary is not re-sent: 2 dictionary messages for 3 batches.
    let dict_msgs = count_messages(&bytes, 2);
    assert_eq!(dict_msgs, 2);
}

/// Count encapsulated messages with the given `MessageHeader` type tag (best effort: reads the
/// root table's `header_type` slot through the vtable).
fn count_messages(bytes: &[u8], header: u8) -> usize {
    let rd32 = |p: usize| i32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
    let mut pos = 0;
    let mut n = 0;
    while pos + 8 <= bytes.len() {
        let len = rd32(pos + 4) as usize;
        if len == 0 {
            break;
        }
        let meta = &bytes[pos + 8..pos + 8 + len];
        let root = u32::from_le_bytes(meta[0..4].try_into().unwrap()) as usize;
        let vt = (root as i64 - i32::from_le_bytes(meta[root..root + 4].try_into().unwrap()) as i64)
            as usize;
        let slot = u16::from_le_bytes(meta[vt + 6..vt + 8].try_into().unwrap()) as usize;
        let ht = if slot == 0 { 0 } else { meta[root + slot] };
        // bodyLength: vtable slot 3
        let vt_len = u16::from_le_bytes(meta[vt..vt + 2].try_into().unwrap()) as usize;
        let body = if vt_len > 10 {
            let s = u16::from_le_bytes(meta[vt + 10..vt + 12].try_into().unwrap()) as usize;
            if s == 0 {
                0
            } else {
                i64::from_le_bytes(meta[root + s..root + s + 8].try_into().unwrap()) as usize
            }
        } else {
            0
        };
        if ht == header {
            n += 1;
        }
        pos += 8 + len + body;
    }
    n
}

#[test]
fn dictionary_with_nulls_roundtrips_ffi_and_ipc() {
    let col = dict_col(&[Some(1), None, Some(0), None], &["x", "y"]);
    let field = Field::new("d", col.data_type.clone(), true);
    let arr = export_column(&col).unwrap();
    let sch = export_field(&field);
    let back = unsafe { import_column(arr, &sch) }.unwrap();
    assert_eq!(back.null_count, 2);
    let vals: Vec<_> = (0..4).map(|r| back.str_at(r)).collect();
    assert_eq!(vals, vec![Some("y"), None, Some("x"), None]);

    let schema = Schema::new(vec![field]);
    let batch = RecordBatch::try_new(schema.clone(), vec![col]).unwrap();
    let bytes = write_ipc_stream(Vec::new(), &schema, &[batch]).unwrap();
    let (_, bs) = read_ipc_stream(&bytes).unwrap();
    let c = &bs[0].columns[0];
    assert_eq!((0..4).map(|r| c.str_at(r)).collect::<Vec<_>>(), vals);
}

#[test]
fn large_utf8_roundtrips_ffi_and_ipc() {
    let items = [Some("alpha"), None, Some(""), Some("δέλτα")];
    let col = large_utf8(&items);
    let field = Field::new("l", DataType::LargeUtf8, true);
    let back =
        unsafe { import_column(export_column(&col).unwrap(), &export_field(&field)) }.unwrap();
    assert_eq!((0..4).map(|r| back.str_at(r)).collect::<Vec<_>>(), items);

    // Sliced on the C side.
    let mut arr = export_column(&col).unwrap();
    arr.offset = 2;
    arr.length = 2;
    arr.null_count = -1;
    let sl = unsafe { import_column(arr, &export_field(&field)) }.unwrap();
    assert_eq!(
        (0..2).map(|r| sl.str_at(r)).collect::<Vec<_>>(),
        &items[2..]
    );

    let schema = Schema::new(vec![field]);
    let batch = RecordBatch::try_new(schema.clone(), vec![col]).unwrap();
    let (_, bs) =
        read_ipc_stream(&write_ipc_stream(Vec::new(), &schema, &[batch]).unwrap()).unwrap();
    let c = &bs[0].columns[0];
    assert_eq!((0..4).map(|r| c.str_at(r)).collect::<Vec<_>>(), items);
}

#[test]
fn nonzero_offset_on_primitive_bool_and_dictionary() {
    // Primitive with nulls, offset 3 (crosses no byte boundary) and offset 9 (does).
    let prim: Vec<Option<i32>> = (0..20).map(|i| (i % 3 != 0).then_some(i * 10)).collect();
    let pcol = Column::from_nullable_primitive::<i32>(DataType::Int32, &prim);
    let pf = Field::new("p", DataType::Int32, true);
    for off in [3usize, 9] {
        let mut a = export_column(&pcol).unwrap();
        a.offset = off as i64;
        a.length = 8;
        a.null_count = -1;
        let c = unsafe { import_column(a, &export_field(&pf)) }.unwrap();
        for r in 0..8 {
            let want = prim[off + r];
            assert_eq!(c.is_valid(r), want.is_some(), "offset {off} row {r}");
            if let Some(v) = want {
                assert_eq!(c.values_typed::<i32>()[r], v);
            }
        }
    }

    let bools: Vec<bool> = (0..19).map(|i| i % 4 == 1).collect();
    let bcol = Column::from_bools(&bools);
    let bf = Field::new("b", DataType::Bool, false);
    let mut a = export_column(&bcol).unwrap();
    a.offset = 5;
    a.length = 12;
    let c = unsafe { import_column(a, &export_field(&bf)) }.unwrap();
    assert_eq!(
        (0..12).map(|r| c.bool_at(r).unwrap()).collect::<Vec<_>>(),
        bools[5..17].to_vec()
    );

    let dcol = dict_col(
        &[Some(0), None, Some(2), Some(1), None, Some(2)],
        &["a", "b", "c"],
    );
    let df = Field::new("d", dcol.data_type.clone(), true);
    let mut a = export_column(&dcol).unwrap();
    a.offset = 2;
    a.length = 3;
    a.null_count = -1;
    let c = unsafe { import_column(a, &export_field(&df)) }.unwrap();
    assert_eq!(
        (0..3).map(|r| c.str_at(r)).collect::<Vec<_>>(),
        vec![Some("c"), Some("b"), None]
    );
    assert_eq!(c.null_count, 1);
}

#[test]
fn struct_level_offset_slices_every_column() {
    let schema = Schema::new(vec![
        Field::new("n", DataType::UInt64, false),
        Field::new("s", DataType::Utf8, true),
        Field::new("d", dict_type(DataType::UInt16), true),
    ]);
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Column::from_slice::<u64>(DataType::UInt64, &[10, 11, 12, 13, 14]),
            Column::from_opt_strs(&[Some("a"), Some("b"), None, Some("d"), Some("e")]),
            dict_col(&[Some(0), Some(1), Some(0), None, Some(1)], &["X", "Y"]),
        ],
    )
    .unwrap();
    let (mut arr, sch) = export_record_batch(&batch).unwrap();
    arr.offset = 1;
    arr.length = 3;
    let b = unsafe { import_record_batch(arr, &sch) }.unwrap();
    assert_eq!(b.num_rows, 3);
    assert_eq!(b.columns[0].values_typed::<u64>(), &[11, 12, 13]);
    assert_eq!(
        (0..3).map(|r| b.columns[1].str_at(r)).collect::<Vec<_>>(),
        vec![Some("b"), None, Some("d")]
    );
    assert_eq!(
        (0..3).map(|r| b.columns[2].str_at(r)).collect::<Vec<_>>(),
        vec![Some("Y"), Some("X"), None]
    );

    // A struct slice past the children's length is refused.
    let (mut arr, sch) = export_record_batch(&batch).unwrap();
    arr.offset = 3;
    arr.length = 3;
    assert!(unsafe { import_record_batch(arr, &sch) }.is_err());
}

/// Overwrite buffer `idx` of an exported array (the buffer pointer array belongs to the export).
unsafe fn set_buffer(arr: &mut rnanoarrow::ArrowArray, idx: usize, p: *const c_void) {
    *arr.buffers.add(idx) = p;
}

#[test]
fn malformed_c_arrays_are_rejected() {
    // LargeUtf8 with a null offsets pointer.
    let col = large_utf8(&[Some("ab")]);
    let f = Field::new("l", DataType::LargeUtf8, true);
    let mut a = export_column(&col).unwrap();
    unsafe { set_buffer(&mut a, 1, std::ptr::null()) };
    let err = unsafe { import_column(a, &export_field(&f)) }.unwrap_err();
    assert!(err.contains("offsets"), "{err}");

    // Dictionary array with too few buffers.
    let d = dict_col(&[Some(0)], &["a"]);
    let df = Field::new("d", d.data_type.clone(), true);
    let mut a = export_column(&d).unwrap();
    a.n_buffers = 1;
    let err = unsafe { import_column(a, &export_field(&df)) }.unwrap_err();
    assert!(err.contains("buffers"), "{err}");

    // Primitive with a null values pointer.
    let p = Column::from_slice::<u32>(DataType::UInt32, &[1, 2]);
    let pf = Field::new("p", DataType::UInt32, false);
    let mut a = export_column(&p).unwrap();
    unsafe { set_buffer(&mut a, 1, std::ptr::null()) };
    assert!(unsafe { import_column(a, &export_field(&pf)) }.is_err());

    // Nulls claimed but no validity bitmap.
    let mut a = export_column(&p).unwrap();
    a.null_count = 1;
    let err = unsafe { import_column(a, &export_field(&pf)) }.unwrap_err();
    assert!(err.contains("validity"), "{err}");

    // Dictionary index beyond the dictionary, produced "by C".
    let d = dict_col(&[Some(0), Some(0)], &["a"]);
    let mut a = export_column(&d).unwrap();
    let bad = Buffer64::from_slice::<u16>(&[0, 7]);
    unsafe { set_buffer(&mut a, 1, bad.as_ptr() as *const c_void) };
    let err = unsafe { import_column(a, &export_field(&df)) }.unwrap_err();
    assert!(err.contains("dictionary index"), "{err}");
    drop(bad);

    // Utf8 offsets that run backwards.
    let s = Column::from_strs(&["abc", "d"]);
    let sf = Field::new("s", DataType::Utf8, false);
    let mut a = export_column(&s).unwrap();
    let bad = Buffer64::from_slice::<i32>(&[0, 3, 1]);
    unsafe { set_buffer(&mut a, 1, bad.as_ptr() as *const c_void) };
    assert!(unsafe { import_column(a, &export_field(&sf)) }.is_err());
    drop(bad);
}

unsafe extern "C" fn release_noop(s: *mut ArrowSchema) {
    (*s).release = None;
}

fn raw_schema(format: &'static [u8], name: &'static [u8], metadata: *const c_char) -> ArrowSchema {
    let mut s = ArrowSchema::empty();
    s.format = format.as_ptr() as *const c_char;
    s.name = name.as_ptr() as *const c_char;
    s.metadata = metadata;
    s.release = Some(release_noop);
    s
}

#[test]
fn non_utf8_names_and_metadata_are_errors() {
    let ok = raw_schema(b"i\0", b"good\0", std::ptr::null());
    assert_eq!(unsafe { import_field(&ok) }.unwrap().name, "good");

    let bad_name = raw_schema(b"i\0", b"\xff\xfe\0", std::ptr::null());
    let err = unsafe { import_field(&bad_name) }.unwrap_err();
    assert!(err.contains("UTF-8"), "{err}");

    // One pair: key "k\xff" (2 bytes), value "v" (1 byte).
    let mut meta = Vec::new();
    meta.extend_from_slice(&1i32.to_ne_bytes());
    meta.extend_from_slice(&2i32.to_ne_bytes());
    meta.extend_from_slice(b"k\xff");
    meta.extend_from_slice(&1i32.to_ne_bytes());
    meta.extend_from_slice(b"v");
    let bad_meta = raw_schema(b"i\0", b"x\0", meta.as_ptr() as *const c_char);
    let err = unsafe { import_field(&bad_meta) }.unwrap_err();
    assert!(err.contains("UTF-8"), "{err}");
}

#[test]
fn fixed_size_binary_width_is_never_negative() {
    assert_eq!(DataType::FixedSizeBinary(-1).byte_width(), None);
    assert!(DataType::from_c_format("w:-3").is_err());
}

/// Export hands C the crate's own buffers: every `ArrowArray.buffers[i]` is the address of the
/// corresponding `Buffer64`, for validity, values, offsets, data and dictionary values.
#[test]
fn export_is_zero_copy() {
    let prim =
        Column::from_nullable_primitive::<f64>(DataType::Float64, &[Some(1.0), None, Some(3.0)]);
    let s = Column::from_opt_strs(&[Some("ab"), None, Some("cde")]);
    let d = dict_col(&[Some(1), None, Some(0)], &["x", "y"]);
    let schema = Schema::new(vec![
        Field::new("p", prim.data_type.clone(), true),
        Field::new("s", DataType::Utf8, true),
        Field::new("d", d.data_type.clone(), true),
    ]);
    let batch = RecordBatch::try_new(schema, vec![prim, s, d]).unwrap();
    let (arr, _sch) = export_record_batch(&batch).unwrap();
    let buf =
        |a: *mut rnanoarrow::ArrowArray, i: usize| unsafe { *(*a).buffers.add(i) as *const u8 };
    let child = |i: usize| unsafe { *arr.children.add(i) };

    let (p, s, d) = (&batch.columns[0], &batch.columns[1], &batch.columns[2]);
    assert_eq!(buf(child(0), 0), p.validity.as_ref().unwrap().as_ptr());
    assert_eq!(buf(child(0), 1), p.values.as_ptr());
    assert_eq!(buf(child(1), 0), s.validity.as_ref().unwrap().as_ptr());
    assert_eq!(buf(child(1), 1), s.offsets.as_ref().unwrap().as_ptr());
    assert_eq!(buf(child(1), 2), s.values.as_ptr());
    assert_eq!(buf(child(2), 1), d.values.as_ptr());
    let dict = d.dictionary.as_ref().unwrap();
    let dict_arr = unsafe { (*child(2)).dictionary };
    assert_eq!(buf(dict_arr, 1), dict.offsets.as_ref().unwrap().as_ptr());
    assert_eq!(buf(dict_arr, 2), dict.values.as_ptr());
}
