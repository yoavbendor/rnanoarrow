// Licensed under the Apache License, Version 2.0.

//! Chunked writer: chunk boundaries, zero copy, IPC output, background sink, and error paths.

use std::io;
use std::time::Instant;

use rnanoarrow::{
    read_ipc_stream, spawn_sink, BatchSink, ChunkedTable, ChunkedWriter, Column, DataType, Field,
    IpcStreamWriter, RecordBatch, Schema,
};

fn dict_type() -> DataType {
    DataType::Dictionary {
        index_type: Box::new(DataType::UInt16),
        value_type: Box::new(DataType::Utf8),
        ordered: false,
    }
}

fn schema() -> Schema {
    Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new("v", DataType::Int32, true),
        Field::new("f", DataType::Float64, false),
        Field::new("flag", DataType::Bool, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("cat", dict_type(), true),
        Field::new("key", DataType::FixedSizeBinary(4), false),
    ])
}

const CATS: [&str; 3] = ["alpha", "beta", "gamma"];

fn dict_values() -> Column {
    Column::from_strs(&CATS)
}

fn table(rows_per_chunk: usize) -> ChunkedTable {
    ChunkedTable::new(schema(), rows_per_chunk, vec![(5, dict_values())]).unwrap()
}

/// Push rows `0..n` of the test data. Nulls: `v` every 7th row; `name` and `cat` only in the
/// first 1000 rows (so later chunks have no nulls there).
fn fill<S: BatchSink>(w: &mut ChunkedWriter<S>, n: usize) -> io::Result<()> {
    for i in 0..n {
        let t = &mut w.table;
        t.push(0, i as u64 * 3);
        if i % 7 == 0 {
            t.push_null(1);
        } else {
            t.push(1, i as i32 - 500);
        }
        t.push(2, i as f64 * 0.5 - 3.25);
        t.push_bool(3, i % 3 == 0);
        if i < 1000 && i % 5 == 0 {
            t.push_null(4);
        } else {
            t.push_str(4, &format!("row-{i}"));
        }
        if i < 1000 && i % 9 == 0 {
            t.push_null(5);
        } else {
            t.push(5, (i % 3) as u16);
        }
        t.push_bytes(6, &[i as u8, (i >> 8) as u8, 0xAB, 0xCD]);
        w.end_row()?;
    }
    Ok(())
}

/// Check row `r` of `batch` against global row `i` of the test data.
fn check_row(batch: &RecordBatch, r: usize, i: usize) {
    let c = &batch.columns;
    assert_eq!(c[0].values_typed::<u64>()[r], i as u64 * 3, "id row {i}");
    if i % 7 == 0 {
        assert!(!c[1].is_valid(r), "v row {i} should be null");
    } else {
        assert_eq!(c[1].values_typed::<i32>()[r], i as i32 - 500, "v row {i}");
    }
    assert_eq!(
        c[2].values_typed::<f64>()[r],
        i as f64 * 0.5 - 3.25,
        "f row {i}"
    );
    assert_eq!(c[3].bool_at(r), Some(i % 3 == 0), "flag row {i}");
    if i < 1000 && i % 5 == 0 {
        assert_eq!(c[4].str_at(r), None, "name row {i}");
    } else {
        assert_eq!(
            c[4].str_at(r),
            Some(format!("row-{i}").as_str()),
            "name row {i}"
        );
    }
    if i < 1000 && i % 9 == 0 {
        assert_eq!(c[5].str_at(r), None, "cat row {i}");
    } else {
        assert_eq!(c[5].str_at(r), Some(CATS[i % 3]), "cat row {i}");
    }
    assert_eq!(
        &c[6].values.as_bytes()[r * 4..r * 4 + 4],
        &[i as u8, (i >> 8) as u8, 0xAB, 0xCD],
        "key row {i}"
    );
}

fn check_all(batches: &[RecordBatch], total: usize) {
    let mut offset = 0;
    for b in batches {
        b.validate().unwrap();
        for r in 0..b.num_rows {
            check_row(b, r, offset + r);
        }
        offset += b.num_rows;
    }
    assert_eq!(offset, total);
}

#[test]
fn multi_type_chunks_are_correct_and_skip_empty_validity() {
    let mut w = ChunkedWriter::new(table(1000), Vec::<RecordBatch>::new());
    fill(&mut w, 2500).unwrap();
    let batches = w.finish().unwrap();

    let rows: Vec<usize> = batches.iter().map(|b| b.num_rows).collect();
    assert_eq!(rows, vec![1000, 1000, 500]);
    check_all(&batches, 2500);

    for (k, b) in batches.iter().enumerate() {
        assert_eq!(b.schema, schema());
        for c in [0, 2, 3, 6] {
            assert!(b.columns[c].validity.is_none(), "batch {k} column {c}");
        }
        assert!(
            b.columns[1].validity.is_some(),
            "batch {k}: v has nulls in every chunk"
        );
        let late = k > 0;
        assert_eq!(b.columns[4].validity.is_none(), late, "batch {k}: name");
        assert_eq!(b.columns[5].validity.is_none(), late, "batch {k}: cat");
    }
}

#[test]
fn chunks_share_dictionary_and_buffers_are_aligned() {
    let dict = dict_values();
    let dict_ptr = dict.values.as_ptr();
    let table = ChunkedTable::new(schema(), 1000, vec![(5, dict)]).unwrap();
    let mut w = ChunkedWriter::new(table, Vec::<RecordBatch>::new());
    fill(&mut w, 2500).unwrap();
    let batches = w.finish().unwrap();
    assert_eq!(batches.len(), 3);

    for b in &batches {
        let d = b.columns[5].dictionary.as_ref().unwrap();
        assert_eq!(
            d.values.as_ptr(),
            dict_ptr,
            "dictionary values must not be copied"
        );
        for c in &b.columns {
            assert!(
                c.values.is_aligned_64(),
                "values buffer not 64-byte aligned"
            );
        }
        assert!(b.columns[0].values.is_aligned_64());
        assert_eq!(b.columns[0].values.len(), b.num_rows * 8);
    }
}

#[test]
fn ipc_stream_roundtrip_writes_dictionary_once() {
    let sink = IpcStreamWriter::try_new(Vec::<u8>::new(), &schema()).unwrap();
    let mut w = ChunkedWriter::new(table(1000), sink);
    fill(&mut w, 2500).unwrap();
    let bytes = w.finish().unwrap().finish().unwrap();

    assert_eq!(
        count_messages(&bytes, 2),
        1,
        "dictionary must be written once"
    );
    assert_eq!(
        count_messages(&bytes, 3),
        3,
        "one record batch message per chunk"
    );

    let (schema_back, batches) = read_ipc_stream(&bytes).unwrap();
    assert_eq!(schema_back, schema());
    assert_eq!(batches.len(), 3);
    check_all(&batches, 2500);
}

#[test]
fn ipc_rewrites_dictionary_only_when_it_changes() {
    let small = Schema::new(vec![Field::new("cat", dict_type(), false)]);
    let dict_a = Column::from_strs(&["a", "b"]);
    let table = ChunkedTable::new(small.clone(), 2, vec![(0, dict_a)]).unwrap();
    let sink = IpcStreamWriter::try_new(Vec::<u8>::new(), &small).unwrap();
    let mut w = ChunkedWriter::new(table, sink);

    for idx in [0u16, 1] {
        w.table.push(0, idx);
        w.end_row().unwrap();
    }
    w.table
        .set_dictionary(0, Column::from_strs(&["c", "d"]))
        .unwrap();
    for idx in [1u16, 0] {
        w.table.push(0, idx);
        w.end_row().unwrap();
    }
    let bytes = w.finish().unwrap().finish().unwrap();

    assert_eq!(
        count_messages(&bytes, 2),
        2,
        "original dictionary plus one replacement"
    );
    let (_, batches) = read_ipc_stream(&bytes).unwrap();
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].columns[0].str_at(1), Some("b"));
    assert_eq!(batches[1].columns[0].str_at(0), Some("d"));
    assert_eq!(batches[1].columns[0].str_at(1), Some("c"));
}

#[test]
fn thread_sink_delivers_every_row_in_order() {
    let sink = spawn_sink(Vec::<RecordBatch>::new(), 4);
    let mut w = ChunkedWriter::new(table(1000), sink);
    fill(&mut w, 100_000).unwrap();
    let sink = w.finish().unwrap().join().unwrap();
    assert_eq!(sink.len(), 100);
    check_all(&sink, 100_000);
}

/// Fails on the second batch it is given.
struct FailOnSecond {
    seen: usize,
}

impl BatchSink for FailOnSecond {
    fn write_batch(&mut self, _batch: &RecordBatch) -> io::Result<()> {
        self.seen += 1;
        if self.seen == 2 {
            Err(io::Error::other("disk full"))
        } else {
            Ok(())
        }
    }

    fn finish(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn thread_sink_reports_background_error_to_producer() {
    let mut w = ChunkedWriter::new(table(1000), spawn_sink(FailOnSecond { seen: 0 }, 1));
    let pushed = fill(&mut w, 20_000);
    let finished = w.finish();
    let err = pushed
        .err()
        .or(finished.err())
        .expect("the background error must reach the producer");
    assert!(err.to_string().contains("disk full"), "got: {err}");
}

#[test]
fn thread_sink_drop_without_finish_does_not_hang() {
    let sink = spawn_sink(Vec::<RecordBatch>::new(), 2);
    let mut w = ChunkedWriter::new(table(100), sink);
    fill(&mut w, 1000).unwrap();
    drop(w);
}

#[test]
fn unsupported_types_and_bad_dictionaries_are_errors() {
    let bad = |dt: DataType| {
        ChunkedTable::new(Schema::new(vec![Field::new("x", dt, true)]), 10, vec![]).is_err()
    };
    assert!(bad(DataType::LargeUtf8));
    assert!(bad(DataType::Null));
    assert!(bad(DataType::Dictionary {
        index_type: Box::new(DataType::Float32),
        value_type: Box::new(DataType::Utf8),
        ordered: false,
    }));
    assert!(bad(dict_type()), "dictionary values not provided");
    assert!(ChunkedTable::new(schema(), 0, vec![(5, dict_values())]).is_err());
    assert!(ChunkedTable::new(schema(), 10, vec![(5, dict_values()), (5, dict_values())]).is_err());
    assert!(ChunkedTable::new(schema(), 10, vec![(5, Column::from_bools(&[true]))]).is_err());
}

#[test]
fn set_dictionary_needs_an_empty_chunk() {
    let mut t = table(10);
    fill_one_row(&mut t);
    assert!(t.set_dictionary(5, dict_values()).is_err());
    assert!(t.take_batch().is_some());
    assert!(t.set_dictionary(5, dict_values()).is_ok());
    assert!(
        t.set_dictionary(0, dict_values()).is_err(),
        "not a dictionary column"
    );
    assert!(t.take_batch().is_none(), "empty chunk yields no batch");
}

fn fill_one_row(t: &mut ChunkedTable) {
    t.push(0, 1u64);
    t.push(1, 1i32);
    t.push(2, 1.0f64);
    t.push_bool(3, true);
    t.push_str(4, "x");
    t.push(5, 0u16);
    t.push_bytes(6, &[1, 2, 3, 4]);
    t.end_row();
}

#[test]
#[ignore = "release-mode micro benchmark; run with --release --ignored --nocapture"]
fn bench_chunked_push_10m_rows() {
    struct Discard {
        rows: usize,
    }
    impl BatchSink for Discard {
        fn write_batch(&mut self, batch: &RecordBatch) -> io::Result<()> {
            self.rows += batch.num_rows;
            Ok(())
        }
        fn finish(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let schema = Schema::new(vec![
        Field::new("a", DataType::UInt64, false),
        Field::new("b", DataType::UInt32, false),
        Field::new("c", DataType::Float64, false),
    ]);
    let table = ChunkedTable::new(schema, 1 << 16, vec![]).unwrap();
    let mut w = ChunkedWriter::new(table, Discard { rows: 0 });
    let n: u64 = 10_000_000;
    let start = Instant::now();
    for i in 0..n {
        let t = &mut w.table;
        t.push(0, i);
        t.push(1, i as u32);
        t.push(2, i as f64);
        w.end_row().unwrap();
    }
    let sink = w.finish().unwrap();
    let elapsed = start.elapsed();
    assert_eq!(sink.rows, n as usize);
    println!(
        "chunked push: {} rows in {:?}, {:.2} ns/row",
        n,
        elapsed,
        elapsed.as_nanos() as f64 / n as f64
    );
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
#[should_panic(expected = "push::<u64> into column 0")]
fn pushing_a_value_of_the_wrong_width_panics_in_every_build() {
    let schema = Schema {
        fields: vec![Field::new("a", DataType::UInt8, false)],
        metadata: Default::default(),
    };
    let mut t = ChunkedTable::new(schema, 4, vec![]).unwrap();
    t.push::<u64>(0, 7);
}
