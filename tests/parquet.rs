// Licensed under the Apache License, Version 2.0.
#![cfg(feature = "parquet")]

//! Parquet output: written here, read back by pyarrow (`tests/check_parquet.py`).
//! Set `RNANOARROW_PYTHON` to a Python with pyarrow to run the read-back; without it the
//! files are still written (exercising the C++ writer) and only the read-back is skipped.

use std::path::PathBuf;
use std::process::Command;

use rnanoarrow::parquet::{Codec, Encoding, ParquetOptions, ParquetWriter};
use rnanoarrow::{Buffer64, Column, DataType, Field, RecordBatch, Schema, Vec64};

fn dict(indices: &[Option<u16>], values: &[&str]) -> Column {
    let mut bm = rnanoarrow::BitmapBuilder::new();
    let idx: Vec<u16> = indices
        .iter()
        .map(|i| {
            bm.push(i.is_some());
            i.unwrap_or(0)
        })
        .collect();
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

fn schema() -> Schema {
    Schema::new(vec![
        Field::new("t_ns", DataType::UInt64, false),
        Field::new("v", DataType::Float64, true),
        Field::new("ok", DataType::Bool, false),
        Field::new("label", DataType::Utf8, true),
        Field::new(
            "kind",
            DataType::Dictionary {
                index_type: Box::new(DataType::UInt16),
                value_type: Box::new(DataType::Utf8),
                ordered: false,
            },
            true,
        ),
        Field::new("q", DataType::UInt8, false),
    ])
}

/// Batch `b` of 3 rows; values are a function of (b, row) so the checker can recompute them.
fn batch(b: u64) -> RecordBatch {
    let rows = 0..3u64;
    let t: Vec<u64> = rows.clone().map(|r| b * 1000 + r).collect();
    let v: Vec<Option<f64>> = rows
        .clone()
        .map(|r| (r != 1).then_some(b as f64 + r as f64 / 4.0))
        .collect();
    let ok: Vec<bool> = rows.clone().map(|r| (b + r) % 2 == 0).collect();
    let label: Vec<Option<String>> = rows
        .clone()
        .map(|r| (r != 2).then(|| format!("b{b}r{r}")))
        .collect();
    let q: Vec<u8> = rows.clone().map(|r| (r * 3) as u8).collect();
    // Batch 1 uses a different dictionary than batches 0 and 2.
    let kind = if b == 1 {
        dict(&[Some(1), Some(0), None], &["Pdelay_Req", "Announce"])
    } else {
        dict(&[Some(0), None, Some(2)], &["Sync", "Follow_Up", "Enqueue"])
    };
    let mut lb = rnanoarrow::Utf8Builder::new();
    for l in &label {
        lb.push(l.as_deref());
    }
    let mut qv = Vec64::<u8>::new();
    qv.extend_from_slice(&q);
    RecordBatch::try_new(
        schema(),
        vec![
            Column::from_slice(DataType::UInt64, &t),
            Column::from_nullable_primitive(DataType::Float64, &v),
            Column::from_bools(&ok),
            lb.finish(),
            kind,
            Column::from_primitive_buffer(DataType::UInt8, 3, qv.into_buffer()),
        ],
    )
    .unwrap()
}

fn out_path(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rnanoarrow-parquet-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn check_with_pyarrow(path: &PathBuf, row_groups: usize) {
    let Ok(py) = std::env::var("RNANOARROW_PYTHON") else {
        eprintln!(
            "RNANOARROW_PYTHON not set: skipping pyarrow read-back of {}",
            path.display()
        );
        return;
    };
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/check_parquet.py");
    let out = Command::new(py)
        .arg(script)
        .arg(path)
        .arg(row_groups.to_string())
        .output()
        .expect("run python");
    assert!(
        out.status.success(),
        "pyarrow check failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn multi_row_group_file_reads_back() {
    for (name, opts) in [
        ("zstd_auto.parquet", ParquetOptions::default()),
        (
            "plain_uncompressed.parquet",
            ParquetOptions {
                codec: Codec::Uncompressed,
                encoding: Encoding::Plain,
            },
        ),
        (
            "delta.parquet",
            ParquetOptions {
                codec: Codec::Zstd,
                encoding: Encoding::Delta,
            },
        ),
        (
            "bss.parquet",
            ParquetOptions {
                codec: Codec::Zstd,
                encoding: Encoding::ByteStreamSplit,
            },
        ),
    ] {
        let path = out_path(name);
        let mut w = ParquetWriter::create(&path, &schema(), opts).unwrap();
        for b in 0..3 {
            w.write_batch(&batch(b)).unwrap();
        }
        assert_eq!(w.rows(), 9);
        w.close().unwrap();
        check_with_pyarrow(&path, 3);
    }
}

#[test]
fn wrong_schema_and_invalid_batches_are_refused() {
    let path = out_path("refuse.parquet");
    let mut w = ParquetWriter::create(&path, &schema(), ParquetOptions::default()).unwrap();
    let other = Schema::new(vec![Field::new("x", DataType::UInt8, false)]);
    let b =
        RecordBatch::try_new(other, vec![Column::from_slice::<u8>(DataType::UInt8, &[1])]).unwrap();
    let err = w.write_batch(&b).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    let mut bad = batch(0);
    bad.columns[0].len = 4; // lies about its buffer
    assert!(w.write_batch(&bad).is_err());
    w.write_batch(&batch(0)).unwrap();
    w.close().unwrap();
}

#[test]
fn unwritable_path_is_an_error() {
    let err = ParquetWriter::create(
        "/nonexistent-dir/x.parquet",
        &schema(),
        ParquetOptions::default(),
    );
    assert!(err.is_err());
}

#[test]
fn drop_without_close_still_writes_a_footer() {
    let path = out_path("dropped.parquet");
    {
        let mut w = ParquetWriter::create(&path, &schema(), ParquetOptions::default()).unwrap();
        w.write_batch(&batch(0)).unwrap();
    }
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..4], b"PAR1");
    assert_eq!(&bytes[bytes.len() - 4..], b"PAR1");
}

/// The intended pipeline: rows into a `ChunkedTable`, chunks to a `ParquetWriter` on its own
/// thread, one row group per chunk.
#[test]
fn chunked_rows_stream_to_parquet_on_a_background_thread() {
    use rnanoarrow::{spawn_sink, ChunkedTable, ChunkedWriter};
    let kind = DataType::Dictionary {
        index_type: Box::new(DataType::UInt8),
        value_type: Box::new(DataType::Utf8),
        ordered: false,
    };
    let schema = Schema {
        fields: vec![
            Field::new("t_ns", DataType::UInt64, false),
            Field::new("kind", kind, false),
            Field::new("v", DataType::Float64, true),
        ],
        metadata: Default::default(),
    };
    let path =
        std::env::temp_dir().join(format!("rnanoarrow-chunked-{}.parquet", std::process::id()));
    let pw = ParquetWriter::create(&path, &schema, ParquetOptions::default()).unwrap();
    let table =
        ChunkedTable::new(schema, 2, vec![(1, Column::from_strs(&["Sync", "Drop"]))]).unwrap();
    let mut w = ChunkedWriter::new(table, spawn_sink(pw, 2));
    for i in 0..5u64 {
        w.table.push(0, i * 10);
        w.table.push(1, (i % 2) as u8);
        if i == 3 {
            w.table.push_null(2);
        } else {
            w.table.push(2, i as f64 / 2.0);
        }
        w.end_row().unwrap();
    }
    let pw = w.finish().unwrap().join().unwrap();
    assert_eq!(pw.rows(), 5);
    drop(pw);
    if let Ok(py) = std::env::var("RNANOARROW_PYTHON") {
        let code = r#"
import sys, pyarrow.parquet as pq
f = pq.ParquetFile(sys.argv[1])
assert f.metadata.num_row_groups == 3, f.metadata.num_row_groups
t = f.read().to_pydict()
assert t == {"t_ns": [0, 10, 20, 30, 40], "kind": ["Sync", "Drop", "Sync", "Drop", "Sync"],
             "v": [0.0, 0.5, 1.0, None, 2.0]}, t
"#;
        let out = Command::new(py)
            .arg("-c")
            .arg(code)
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = std::fs::remove_file(&path);
}
