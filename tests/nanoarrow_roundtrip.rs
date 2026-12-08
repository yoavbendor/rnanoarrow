// Licensed under the Apache License, Version 2.0.

use rnanoarrow::{
    export_array_stream, export_column, export_field, export_record_batch, import_array_stream,
    import_column, import_record_batch, read_ipc_stream_zero_copy, write_ipc_stream, Buffer64,
    Column, DataType, Field, RecordBatch, Schema, Vec64, ARROW_ALIGNMENT,
};

fn build_rust_sample_batch() -> RecordBatch {
    let dict_values = Column::from_strs(&["Sync", "Follow_Up", "Pdelay_Req"]);
    let cat_indices = Buffer64::from_slice::<u16>(&[0, 1, 0, 2]);
    let cat_col = Column::from_dictionary(
        DataType::UInt16,
        4,
        None,
        0,
        cat_indices,
        dict_values,
        false,
    );

    let schema = Schema::new(vec![
        Field::new("t_ns", DataType::UInt64, false),
        Field::new("code", DataType::UInt16, false),
        Field::new("kind", DataType::UInt8, false),
        Field::new("val", DataType::Float64, true),
        Field::new("flag", DataType::Bool, false),
        Field::new("label", DataType::Utf8, true),
        Field::new(
            "cat",
            DataType::Dictionary {
                index_type: Box::new(DataType::UInt16),
                value_type: Box::new(DataType::Utf8),
                ordered: false,
            },
            false,
        ),
    ])
    .with_metadata(vec![("producer".to_string(), "rnanoarrow".to_string())]);

    let cols = vec![
        Column::from_slice::<u64>(DataType::UInt64, &[100, 250, 500, 1000]),
        Column::from_slice::<u16>(DataType::UInt16, &[7, 42, 7, 999]),
        Column::from_slice::<u8>(DataType::UInt8, &[0, 1, 2, 3]),
        Column::from_nullable_primitive::<f64>(
            DataType::Float64,
            &[Some(1.25), None, Some(-3.5), Some(0.0)],
        ),
        Column::from_bools(&[true, false, true, true]),
        Column::from_opt_strs(&[Some("alpha"), Some("beta"), None, Some("delta_long")]),
        cat_col,
    ];

    RecordBatch::try_new(schema, cols).expect("valid sample RecordBatch")
}

#[cfg_attr(not(feature = "c_nanoarrow_tests"), allow(dead_code))]
/// Sample batch minus the dictionary column (C `nanoarrow_ipc` writer does not support dictionaries).
fn without_dict(b: &RecordBatch) -> RecordBatch {
    let mut schema = b.schema.clone();
    schema.fields.truncate(6);
    RecordBatch::try_new(schema, b.columns[..6].to_vec()).unwrap()
}

/// Which variant of the sample batch a leg is expected to carry.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Sample {
    /// All 7 columns, including the `cat` dictionary column.
    WithDict,
    /// The 6 non-dictionary columns (legs through the C IPC writer, which rejects dictionaries).
    NoDict,
}

fn assert_sample_batch_values(batch: &RecordBatch, which: Sample) {
    assert_eq!(batch.num_rows, 4);
    let names: Vec<&str> = batch.schema.fields.iter().map(|f| f.name.as_str()).collect();
    let mut expected = vec!["t_ns", "code", "kind", "val", "flag", "label"];
    if which == Sample::WithDict {
        expected.push("cat");
    }
    assert_eq!(names, expected, "{which:?} leg has the wrong schema");
    assert_eq!(batch.columns.len(), expected.len());
    batch.validate().expect("sample batch validates");

    assert_eq!(batch.columns[0].values_typed::<u64>(), &[100, 250, 500, 1000]);
    assert_eq!(batch.columns[1].values_typed::<u16>(), &[7, 42, 7, 999]);
    assert_eq!(batch.columns[2].values_typed::<u8>(), &[0, 1, 2, 3]);

    let c3 = &batch.columns[3];
    assert_eq!(c3.null_count, 1);
    assert!(c3.is_valid(0));
    assert!(!c3.is_valid(1));
    assert!(c3.is_valid(2));
    assert!(c3.is_valid(3));
    assert_eq!(c3.values_typed::<f64>()[0], 1.25);
    assert_eq!(c3.values_typed::<f64>()[2], -3.5);
    assert_eq!(c3.values_typed::<f64>()[3], 0.0);

    let c4 = &batch.columns[4];
    assert_eq!(
        (0..4).map(|i| c4.bool_at(i)).collect::<Vec<_>>(),
        vec![Some(true), Some(false), Some(true), Some(true)]
    );

    let c5 = &batch.columns[5];
    assert_eq!(c5.null_count, 1);
    assert_eq!(c5.str_at(0), Some("alpha"));
    assert_eq!(c5.str_at(1), Some("beta"));
    assert_eq!(c5.str_at(2), None);
    assert_eq!(c5.str_at(3), Some("delta_long"));

    if which == Sample::NoDict {
        assert!(batch
            .columns
            .iter()
            .all(|c| !matches!(c.data_type, DataType::Dictionary { .. })));
        return;
    }
    let c6 = &batch.columns[6];
    assert_eq!(
        c6.data_type,
        DataType::Dictionary {
            index_type: Box::new(DataType::UInt16),
            value_type: Box::new(DataType::Utf8),
            ordered: false,
        }
    );
    assert_eq!(c6.dictionary.as_ref().unwrap().len, 3);
    assert_eq!(c6.str_at(0), Some("Sync"));
    assert_eq!(c6.str_at(1), Some("Follow_Up"));
    assert_eq!(c6.str_at(2), Some("Sync"));
    assert_eq!(c6.str_at(3), Some("Pdelay_Req"));
}

#[test]
fn vec64_and_buffer64_alignment_and_zero_copy_freeze() {
    let mut v = Vec64::<u64>::new();
    for i in 0..1024u64 {
        v.push(i * 7);
    }
    let raw_ptr = v.as_slice().as_ptr() as usize;
    assert_eq!(raw_ptr % ARROW_ALIGNMENT, 0, "Vec64 must be 64-byte aligned");

    let buf = v.into_buffer();
    assert_eq!(
        buf.as_ptr() as usize,
        raw_ptr,
        "Vec64::into_buffer must be O(1) zero-copy"
    );
    assert_eq!(buf.len(), 1024 * 8);
    assert_eq!(buf.as_typed::<u64>()[512], 512 * 7);

    let sub = buf.slice_bytes(64, 128);
    assert_eq!(sub.as_ptr() as usize, raw_ptr + 64);
    assert_eq!(sub.as_ptr() as usize % ARROW_ALIGNMENT, 0);
    assert_eq!(sub.as_typed::<u64>()[0], 8 * 7);
}

#[test]
fn pure_rust_ffi_and_offset_slice_roundtrip() {
    let batch = build_rust_sample_batch();
    let orig_ts_ptr = batch.columns[0].values.as_ptr();

    let (c_arr, c_schema) = export_record_batch(&batch).unwrap();
    let imported = unsafe { import_record_batch(c_arr, &c_schema) }.expect("import_record_batch");
    assert_eq!(
        imported.columns[0].values.as_ptr(),
        orig_ts_ptr,
        "FFI export -> import must share the exact buffer pointer without copying"
    );
    assert_sample_batch_values(&imported, Sample::WithDict);
    assert_eq!(
        imported.schema.metadata,
        vec![("producer".to_string(), "rnanoarrow".to_string())]
    );

    // Also test non-zero ArrowArray.offset on primitive, bool, and utf8 columns.
    let utf8_col = Column::from_opt_strs(&[Some("skip0"), None, Some("keep2"), Some("keep3")]);
    let utf8_field = Field::new("s", DataType::Utf8, true);
    let mut raw_col = export_column(&utf8_col).unwrap();
    let raw_field = export_field(&utf8_field);
    raw_col.offset = 1;
    raw_col.length = 3;
    raw_col.null_count = -1; // force bitmap recount
    let sliced = unsafe { import_column(raw_col, &raw_field) }.expect("sliced utf8 import");
    assert_eq!(sliced.len, 3);
    assert_eq!(sliced.null_count, 1);
    assert_eq!(sliced.str_at(0), None);
    assert_eq!(sliced.str_at(1), Some("keep2"));
    assert_eq!(sliced.str_at(2), Some("keep3"));
}

#[test]
fn pure_rust_ipc_zero_copy_alignment_and_multi_batch() {
    let b1 = build_rust_sample_batch();
    let b2 = build_rust_sample_batch();
    let bytes = write_ipc_stream(Vec::new(), &b1.schema, &[b1.clone(), b2]).expect("write_ipc");

    let stream_buf = Buffer64::from_bytes(&bytes);
    let base = stream_buf.as_ptr() as usize;
    let end = base + stream_buf.len();

    let (schema, batches) =
        read_ipc_stream_zero_copy(&stream_buf).expect("read_ipc_stream_zero_copy");
    assert_eq!(schema, b1.schema);
    assert_eq!(batches.len(), 2);

    for batch in &batches {
        assert_sample_batch_values(batch, Sample::WithDict);
        for (idx, col) in batch.columns.iter().enumerate() {
            if !col.values.is_empty() {
                let p = col.values.as_ptr() as usize;
                assert!(
                    p >= base && p < end,
                    "column {idx} values pointer must point inside stream_buf (zero copy)"
                );
                assert_eq!(
                    p % ARROW_ALIGNMENT,
                    0,
                    "column {idx} values buffer in IPC stream must sit on a 64-byte boundary"
                );
            }
        }
    }
}

#[test]
fn empty_zero_row_batch_ffi_and_ipc() {
    let schema = Schema::new(vec![
        Field::new("a", DataType::UInt64, false),
        Field::new("b", DataType::Utf8, true),
    ]);
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Column::from_slice::<u64>(DataType::UInt64, &[]),
            Column::from_opt_strs::<&str>(&[]),
        ],
    )
    .unwrap();

    let stream = export_array_stream(schema.clone(), vec![Ok(batch.clone())]);
    let (s2, bs2) = unsafe { import_array_stream(stream) }.unwrap();
    assert_eq!(s2, schema);
    assert_eq!(bs2.len(), 1);
    assert_eq!(bs2[0].num_rows, 0);

    let ipc = write_ipc_stream(Vec::new(), &schema, &[batch]).unwrap();
    let buf = Buffer64::from_bytes(&ipc);
    let (s3, bs3) = read_ipc_stream_zero_copy(&buf).unwrap();
    assert_eq!(s3, schema);
    assert_eq!(bs3.len(), 1);
    assert_eq!(bs3[0].num_rows, 0);
}

// =============================================================================
// Bidirectional Apache C `nanoarrow` + `nanoarrow_ipc` Oracle Tests
// (`cargo test --features c_nanoarrow_tests`)
// =============================================================================

#[cfg(feature = "c_nanoarrow_tests")]
mod c_nanoarrow_oracle {
    use super::*;
    use rnanoarrow::{ArrowArray, ArrowArrayStream, ArrowSchema};
    use std::ffi::c_int;

    extern "C" {
        fn cna_make_sample_batch(
            out_array: *mut ArrowArray,
            out_schema: *mut ArrowSchema,
        ) -> c_int;
        fn cna_validate_and_check_sample_batch(
            array: *const ArrowArray,
            schema: *const ArrowSchema,
        ) -> c_int;
        fn cna_ipc_bytes_to_stream(
            data: *const u8,
            len: usize,
            out_stream: *mut ArrowArrayStream,
        ) -> c_int;
        fn cna_stream_to_ipc_bytes(
            in_stream: *mut ArrowArrayStream,
            out_ptr: *mut *mut u8,
            out_len: *mut usize,
        ) -> c_int;
        fn cna_free_bytes(ptr: *mut u8);
        fn cna_validate_full(array: *const ArrowArray, schema: *const ArrowSchema) -> c_int;
    }

    /// Decode IPC bytes with C `nanoarrow_ipc`, validating each batch FULL in C, then import
    /// the batches into rnanoarrow over the C Stream interface.
    fn c_ipc_read_validated(bytes: &[u8]) -> (Schema, Vec<RecordBatch>) {
        // Pass 1: FULL validation of every batch in C.
        let mut st = ArrowArrayStream::empty();
        assert_eq!(unsafe { cna_ipc_bytes_to_stream(bytes.as_ptr(), bytes.len(), &mut st) }, 0);
        let mut sch = ArrowSchema::empty();
        assert_eq!(unsafe { (st.get_schema.unwrap())(&mut st, &mut sch) }, 0);
        loop {
            let mut arr = ArrowArray::empty();
            let rc = unsafe { (st.get_next.unwrap())(&mut st, &mut arr) };
            assert_eq!(rc, 0, "C nanoarrow_ipc get_next failed");
            if arr.is_released() {
                break;
            }
            assert_eq!(unsafe { cna_validate_full(&arr, &sch) }, 0, "C FULL validation failed");
        }
        drop(st);
        // Pass 2: import through the C Stream interface.
        let mut st = ArrowArrayStream::empty();
        assert_eq!(unsafe { cna_ipc_bytes_to_stream(bytes.as_ptr(), bytes.len(), &mut st) }, 0);
        unsafe { import_array_stream(st) }.expect("import C IPC stream")
    }

    fn strs(c: &Column) -> Vec<Option<String>> {
        (0..c.len).map(|r| c.str_at(r).map(str::to_string)).collect()
    }

    fn dict_of(indices: &[Option<u16>], values: &[&str]) -> Column {
        let idx: Vec<u16> = indices.iter().map(|i| i.unwrap_or(0)).collect();
        let mut bm = rnanoarrow::BitmapBuilder::with_capacity(indices.len());
        for i in indices {
            bm.push(i.is_some());
        }
        let (bits, nulls) = bm.finish();
        Column::from_dictionary(
            DataType::UInt16,
            indices.len(),
            (nulls > 0).then_some(bits),
            nulls,
            Buffer64::from_slice(&idx),
            Column::from_strs(values),
            false,
        )
    }

    fn opt(v: &[Option<&str>]) -> Vec<Option<String>> {
        v.iter().map(|s| s.map(str::to_string)).collect()
    }

    /// Dictionary column with null indices: C FULL validation over C Data and through C IPC.
    #[test]
    fn dictionary_with_nulls_through_c() {
        let col = dict_of(&[Some(2), None, Some(0), None, Some(1)], &["a", "b", "c"]);
        let schema = Schema::new(vec![Field::new("d", col.data_type.clone(), true)]);
        let batch = RecordBatch::try_new(schema.clone(), vec![col]).unwrap();

        let (arr, sch) = export_record_batch(&batch).unwrap();
        assert_eq!(unsafe { cna_validate_full(&arr, &sch) }, 0);

        let bytes = write_ipc_stream(Vec::new(), &schema, &[batch]).unwrap();
        let (s, bs) = c_ipc_read_validated(&bytes);
        assert_eq!(s, schema);
        assert_eq!(
            strs(&bs[0].columns[0]),
            opt(&[Some("c"), None, Some("a"), None, Some("b")])
        );
    }

    /// Batches with different dictionaries: rnanoarrow writes replacement DictionaryBatches and
    /// C `nanoarrow_ipc` must decode each batch against the dictionary in force for it.
    #[test]
    fn changing_dictionaries_through_c_ipc_reader() {
        let ty = dict_of(&[Some(0)], &["x"]).data_type;
        let schema = Schema::new(vec![Field::new("d", ty, true)]);
        let batches = [
            dict_of(&[Some(0), Some(1)], &["Sync", "Follow_Up"]),
            dict_of(&[Some(1), Some(1), None], &["Pdelay_Req", "Announce"]),
            dict_of(&[Some(1), Some(1), None], &["Pdelay_Req", "Announce"]),
            dict_of(&[Some(2), Some(0)], &["p", "q", "r"]),
        ]
        .map(|c| RecordBatch::try_new(schema.clone(), vec![c]).unwrap());
        let bytes = write_ipc_stream(Vec::new(), &schema, &batches).unwrap();

        let (_, bs) = c_ipc_read_validated(&bytes);
        assert_eq!(bs.len(), 4);
        assert_eq!(strs(&bs[0].columns[0]), opt(&[Some("Sync"), Some("Follow_Up")]));
        assert_eq!(strs(&bs[1].columns[0]), opt(&[Some("Announce"), Some("Announce"), None]));
        assert_eq!(strs(&bs[2].columns[0]), strs(&bs[1].columns[0]));
        assert_eq!(strs(&bs[3].columns[0]), opt(&[Some("r"), Some("p")]));
    }

    /// LargeUtf8 over C Data (FULL validation) and through the C IPC reader and writer.
    #[test]
    fn large_utf8_through_c() {
        let items = [Some("alpha"), None, Some(""), Some("δέλτα")];
        let mut offs = vec![0i64];
        let mut data = Vec::new();
        let mut bm = rnanoarrow::BitmapBuilder::new();
        for s in items {
            data.extend_from_slice(s.unwrap_or("").as_bytes());
            offs.push(data.len() as i64);
            bm.push(s.is_some());
        }
        let (bits, nulls) = bm.finish();
        let col = Column {
            data_type: DataType::LargeUtf8,
            len: 4,
            null_count: nulls,
            validity: Some(bits),
            offsets: Some(Buffer64::from_slice(&offs)),
            values: Buffer64::from_bytes(&data),
            dictionary: None,
        };
        let schema = Schema::new(vec![Field::new("l", DataType::LargeUtf8, true)]);
        let batch = RecordBatch::try_new(schema.clone(), vec![col]).unwrap();
        let (arr, sch) = export_record_batch(&batch).unwrap();
        assert_eq!(unsafe { cna_validate_full(&arr, &sch) }, 0);

        let bytes = write_ipc_stream(Vec::new(), &schema, std::slice::from_ref(&batch)).unwrap();
        let (_, bs) = c_ipc_read_validated(&bytes);
        assert_eq!(strs(&bs[0].columns[0]), opt(&items));

        // C IPC writer -> rnanoarrow zero-copy reader.
        let mut st = export_array_stream(schema.clone(), vec![Ok(batch)]);
        let (mut p, mut n) = (std::ptr::null_mut(), 0usize);
        assert_eq!(unsafe { cna_stream_to_ipc_bytes(&mut st, &mut p, &mut n) }, 0);
        let buf = Buffer64::from_bytes(unsafe { std::slice::from_raw_parts(p, n) });
        unsafe { cna_free_bytes(p) };
        let (_, bs) = read_ipc_stream_zero_copy(&buf).unwrap();
        assert_eq!(strs(&bs[0].columns[0]), opt(&items));
    }

    /// A C-built batch sliced on the C side (struct offset, plus an extra offset on one child):
    /// rnanoarrow must honour both offsets, and its re-export must pass C FULL validation.
    #[test]
    fn c_side_sliced_batch_imports_and_reexports() {
        let mut c_arr = ArrowArray::empty();
        let mut c_schema = ArrowSchema::empty();
        assert_eq!(unsafe { cna_make_sample_batch(&mut c_arr, &mut c_schema) }, 0);
        // Rows 1..4 of the 4-row sample: struct offset 1, length 3.
        c_arr.offset = 1;
        c_arr.length = 3;
        let b = unsafe { import_record_batch(c_arr, &c_schema) }.expect("import sliced batch");
        assert_eq!(b.num_rows, 3);
        assert_eq!(b.columns[0].values_typed::<u64>(), &[250, 500, 1000]);
        assert_eq!(b.columns[1].values_typed::<u16>(), &[42, 7, 999]);
        assert_eq!(b.columns[3].null_count, 1);
        assert!(!b.columns[3].is_valid(0));
        assert_eq!(
            (0..3).map(|i| b.columns[4].bool_at(i)).collect::<Vec<_>>(),
            vec![Some(false), Some(true), Some(true)]
        );
        assert_eq!(strs(&b.columns[5]), opt(&[Some("beta"), None, Some("delta_long")]));
        assert_eq!(strs(&b.columns[6]), opt(&[Some("Follow_Up"), Some("Sync"), Some("Pdelay_Req")]));

        let (arr, sch) = export_record_batch(&b).unwrap();
        assert_eq!(unsafe { cna_validate_full(&arr, &sch) }, 0);

        // Child-level offset on top of the struct offset: shift only the `t_ns` child by one and
        // shrink the struct so it still fits inside every child.
        let mut c_arr = ArrowArray::empty();
        let mut c_schema = ArrowSchema::empty();
        assert_eq!(unsafe { cna_make_sample_batch(&mut c_arr, &mut c_schema) }, 0);
        unsafe {
            let t = *c_arr.children.add(0);
            (*t).offset = 1;
            (*t).length = 3;
        }
        c_arr.offset = 1;
        c_arr.length = 2;
        let b = unsafe { import_record_batch(c_arr, &c_schema) }.unwrap();
        assert_eq!(b.columns[0].values_typed::<u64>(), &[500, 1000]);
        assert_eq!(b.columns[1].values_typed::<u16>(), &[42, 7]);
    }

    /// Cycle 1: `C nanoarrow -> rnanoarrow (zero-copy) -> C nanoarrow` over C Data ABI.
    #[test]
    fn cycle_c_nanoarrow_to_rnanoarrow_to_c_nanoarrow_ffi() {
        let mut c_arr = ArrowArray::empty();
        let mut c_schema = ArrowSchema::empty();
        let rc = unsafe { cna_make_sample_batch(&mut c_arr, &mut c_schema) };
        assert_eq!(rc, 0, "cna_make_sample_batch failed: {rc}");

        // Record original C buffer pointer for column 0 (`t_ns`) to prove zero-copy import.
        let c_col0_buf1 = unsafe {
            let col0 = *c_arr.children.add(0);
            *((*col0).buffers.add(1)) as *const u8
        };

        let batch = unsafe { import_record_batch(c_arr, &c_schema) }
            .expect("import C nanoarrow RecordBatch into rnanoarrow");
        drop(c_schema);

        assert_eq!(
            batch.columns[0].values.as_ptr(),
            c_col0_buf1,
            "import_record_batch from C nanoarrow must be zero-copy"
        );
        assert_eq!(
            batch.schema.metadata,
            vec![("producer".to_string(), "c-nanoarrow".to_string())]
        );
        assert_sample_batch_values(&batch, Sample::WithDict);

        // Re-export back to C nanoarrow and run FULL validation + value check!
        let (re_arr, re_schema) = export_record_batch(&batch).unwrap();
        let vrc = unsafe { cna_validate_and_check_sample_batch(&re_arr, &re_schema) };
        assert_eq!(
            vrc, 0,
            "C nanoarrow FULL validation failed on re-exported batch: {vrc}"
        );
    }

    /// Cycle 2: `rnanoarrow -> C nanoarrow FULL validator` AND
    /// `rnanoarrow ArrowArrayStream -> C nanoarrow_ipc writer -> C nanoarrow_ipc reader -> rnanoarrow`.
    #[test]
    fn cycle_rnanoarrow_to_c_nanoarrow_to_rnanoarrow_stream() {
        let batch1 = build_rust_sample_batch();
        let batch2 = build_rust_sample_batch();

        // Direct FFI check in C nanoarrow
        let (c_arr, c_schema) = export_record_batch(&batch1).unwrap();
        let rc = unsafe { cna_validate_and_check_sample_batch(&c_arr, &c_schema) };
        assert_eq!(
            rc, 0,
            "C nanoarrow rejected rnanoarrow-built RecordBatch: {rc}"
        );
        drop(c_arr);
        drop(c_schema);

        // Export 2-batch ArrowArrayStream -> C nanoarrow_ipc encoder -> bytes
        let (nb1, nb2) = (without_dict(&batch1), without_dict(&batch2));
        let mut out_stream = export_array_stream(nb1.schema.clone(), vec![Ok(nb1.clone()), Ok(nb2)]);
        let mut ipc_ptr: *mut u8 = std::ptr::null_mut();
        let mut ipc_len: usize = 0;
        let wrc = unsafe { cna_stream_to_ipc_bytes(&mut out_stream, &mut ipc_ptr, &mut ipc_len) };
        assert_eq!(wrc, 0, "C nanoarrow_ipc failed to encode rnanoarrow stream: {wrc}");
        let c_ipc_bytes =
            unsafe { std::slice::from_raw_parts(ipc_ptr, ipc_len) }.to_vec();
        unsafe { cna_free_bytes(ipc_ptr) };

        // Decode C-written IPC bytes back through C nanoarrow_ipc into ArrowArrayStream -> rnanoarrow!
        let mut c_read_stream = ArrowArrayStream::empty();
        let rrc = unsafe {
            cna_ipc_bytes_to_stream(c_ipc_bytes.as_ptr(), c_ipc_bytes.len(), &mut c_read_stream)
        };
        assert_eq!(rrc, 0, "cna_ipc_bytes_to_stream failed: {rrc}");

        let (imp_schema, imp_batches) =
            unsafe { import_array_stream(c_read_stream) }.expect("import C IPC stream");
        assert_eq!(imp_schema, nb1.schema);
        assert_eq!(imp_batches.len(), 2);
        assert_sample_batch_values(&imp_batches[0], Sample::NoDict);
        assert_sample_batch_values(&imp_batches[1], Sample::NoDict);
    }

    /// Cycle 3: `rnanoarrow IPC writer -> C nanoarrow_ipc reader + FULL validator -> C nanoarrow_ipc writer -> rnanoarrow zero-copy IPC reader`.
    #[test]
    fn cycle_ipc_rnanoarrow_to_c_nanoarrow_ipc_and_back_zero_copy() {
        let batch1 = build_rust_sample_batch();
        let batch2 = build_rust_sample_batch();

        let rust_ipc = write_ipc_stream(Vec::new(), &batch1.schema, &[batch1.clone(), batch2])
            .expect("rnanoarrow write_ipc_stream");

        // 1. Let C nanoarrow_ipc decode rnanoarrow's IPC bytes and validate every batch with FULL validation!
        let mut c_stream = ArrowArrayStream::empty();
        let rc = unsafe {
            cna_ipc_bytes_to_stream(rust_ipc.as_ptr(), rust_ipc.len(), &mut c_stream)
        };
        assert_eq!(rc, 0, "C nanoarrow_ipc failed to open rnanoarrow IPC stream: {rc}");

        let mut c_schema = ArrowSchema::empty();
        assert_eq!(
            unsafe { (c_stream.get_schema.unwrap())(&mut c_stream, &mut c_schema) },
            0
        );
        let mut seen = 0;
        loop {
            let mut c_batch = ArrowArray::empty();
            let nrc = unsafe { (c_stream.get_next.unwrap())(&mut c_stream, &mut c_batch) };
            assert_eq!(nrc, 0, "C nanoarrow_ipc get_next failed on rnanoarrow IPC: {nrc}");
            if c_batch.is_released() {
                break;
            }
            let vrc = unsafe { cna_validate_and_check_sample_batch(&c_batch, &c_schema) };
            assert_eq!(vrc, 0, "C nanoarrow FULL validation failed on IPC batch {seen}: {vrc}");
            seen += 1;
        }
        assert_eq!(seen, 2);
        drop(c_stream);

        // 2. Re-open in C nanoarrow_ipc, re-encode with C ArrowIpcWriter, and decode zero-copy in rnanoarrow!
        let nb = without_dict(&batch1);
        let rust_ipc6 = write_ipc_stream(Vec::new(), &nb.schema, &[nb.clone(), nb.clone()]).unwrap();
        let mut c_stream2 = ArrowArrayStream::empty();
        assert_eq!(
            unsafe { cna_ipc_bytes_to_stream(rust_ipc6.as_ptr(), rust_ipc6.len(), &mut c_stream2) },
            0
        );
        let mut c_out_ptr: *mut u8 = std::ptr::null_mut();
        let mut c_out_len: usize = 0;
        assert_eq!(
            unsafe { cna_stream_to_ipc_bytes(&mut c_stream2, &mut c_out_ptr, &mut c_out_len) },
            0
        );
        let c_ipc_buf =
            Buffer64::from_bytes(unsafe { std::slice::from_raw_parts(c_out_ptr, c_out_len) });
        unsafe { cna_free_bytes(c_out_ptr) };

        let (final_schema, final_batches) = read_ipc_stream_zero_copy(&c_ipc_buf)
            .expect("rnanoarrow zero-copy decode of C nanoarrow_ipc stream");
        assert_eq!(final_schema, nb.schema);
        assert_eq!(final_batches.len(), 2);
        assert_sample_batch_values(&final_batches[0], Sample::NoDict);
        assert_sample_batch_values(&final_batches[1], Sample::NoDict);
    }

    /// Cycle 4: Every supported primitive, binary, fixed-size binary, and dictionary type
    /// round-tripped through C `nanoarrow_ipc` (`rnanoarrow IPC -> C nanoarrow_ipc -> rnanoarrow IPC`).
    #[test]
    fn cycle_all_types_matrix_through_c_nanoarrow_ipc() {
        let schema = Schema::new(vec![
            Field::new("i8", DataType::Int8, false),
            Field::new("i16", DataType::Int16, false),
            Field::new("i32", DataType::Int32, false),
            Field::new("i64", DataType::Int64, false),
            Field::new("u8", DataType::UInt8, false),
            Field::new("u16", DataType::UInt16, false),
            Field::new("u32", DataType::UInt32, false),
            Field::new("u64", DataType::UInt64, false),
            Field::new("f32", DataType::Float32, false),
            Field::new("f64", DataType::Float64, false),
            Field::new("fsb4", DataType::FixedSizeBinary(4), false),
        ]);

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Column::from_slice::<i8>(DataType::Int8, &[-8, 0, 127]),
                Column::from_slice::<i16>(DataType::Int16, &[-1000, 0, 1000]),
                Column::from_slice::<i32>(DataType::Int32, &[-100_000, 0, 100_000]),
                Column::from_slice::<i64>(DataType::Int64, &[-9_000_000_000, 0, 9_000_000_000]),
                Column::from_slice::<u8>(DataType::UInt8, &[0, 1, 255]),
                Column::from_slice::<u16>(DataType::UInt16, &[0, 42, 65535]),
                Column::from_slice::<u32>(DataType::UInt32, &[0, 7, 4_000_000_000]),
                Column::from_slice::<u64>(DataType::UInt64, &[0, 99, u64::MAX - 1]),
                Column::from_slice::<f32>(DataType::Float32, &[-1.5, 0.0, 3.25]),
                Column::from_slice::<f64>(DataType::Float64, &[-1e12, 0.0, 1e12]),
                Column::from_primitive_buffer(
                    DataType::FixedSizeBinary(4),
                    3,
                    Buffer64::from_bytes(b"ABCD1234WXYZ"),
                ),
            ],
        )
        .unwrap();

        let rust_ipc = write_ipc_stream(Vec::new(), &schema, &[batch]).unwrap();

        let mut c_stream = ArrowArrayStream::empty();
        let rc = unsafe {
            cna_ipc_bytes_to_stream(rust_ipc.as_ptr(), rust_ipc.len(), &mut c_stream)
        };
        assert_eq!(rc, 0, "C nanoarrow_ipc open all-types failed: {rc}");

        let mut c_out_ptr: *mut u8 = std::ptr::null_mut();
        let mut c_out_len: usize = 0;
        let wrc = unsafe { cna_stream_to_ipc_bytes(&mut c_stream, &mut c_out_ptr, &mut c_out_len) };
        assert_eq!(wrc, 0, "C nanoarrow_ipc re-encode all-types failed: {wrc}");

        let c_buf =
            Buffer64::from_bytes(unsafe { std::slice::from_raw_parts(c_out_ptr, c_out_len) });
        unsafe { cna_free_bytes(c_out_ptr) };

        let (dec_schema, dec_batches) = read_ipc_stream_zero_copy(&c_buf).unwrap();
        assert_eq!(dec_schema, schema);
        assert_eq!(dec_batches.len(), 1);
        let b = &dec_batches[0];
        assert_eq!(b.columns[0].values_typed::<i8>(), &[-8, 0, 127]);
        assert_eq!(b.columns[1].values_typed::<i16>(), &[-1000, 0, 1000]);
        assert_eq!(b.columns[2].values_typed::<i32>(), &[-100_000, 0, 100_000]);
        assert_eq!(
            b.columns[3].values_typed::<i64>(),
            &[-9_000_000_000, 0, 9_000_000_000]
        );
        assert_eq!(b.columns[4].values_typed::<u8>(), &[0, 1, 255]);
        assert_eq!(b.columns[5].values_typed::<u16>(), &[0, 42, 65535]);
        assert_eq!(b.columns[6].values_typed::<u32>(), &[0, 7, 4_000_000_000]);
        assert_eq!(b.columns[7].values_typed::<u64>(), &[0, 99, u64::MAX - 1]);
        assert_eq!(b.columns[8].values_typed::<f32>(), &[-1.5, 0.0, 3.25]);
        assert_eq!(b.columns[9].values_typed::<f64>(), &[-1e12, 0.0, 1e12]);
        assert_eq!(b.columns[10].values.as_bytes(), b"ABCD1234WXYZ");
    }
}
