# rnanoarrow

Tiny, zero-dependency, stable-Rust Arrow library modeled on Apache C `nanoarrow`.

- `Buffer64` / `Vec64<T>`: O(1) freeze, slice and clone. Buffers this crate allocates are 64-byte
  aligned; buffers imported from C or sliced out of an IPC stream keep their source alignment
  (`Buffer64::is_aligned_64` tells you which).
- Arrow C Data / Stream ABI: zero-copy export and import, including arrays sliced by the producer
  (`ArrowArray.offset` on columns and on the top-level struct).
- Arrow IPC stream writer and zero-copy reader (`.arrows`), with dictionaries. A batch whose
  dictionary differs from the last one written gets a replacement `DictionaryBatch` first.
- Types: ints 8-64, f32/f64, bool, utf8/binary (+large), fixed-size binary, dictionary.

## Validation

`Column` fields are public, so `Column::validate()` checks a column's buffers against its type,
length and null count. It checks bitmap and value sizes, offsets (monotonic and inside the data)
and dictionary indices (inside the dictionary). It runs at every boundary where bad
buffers could turn into out-of-bounds reads:

- `RecordBatch::try_new` (and `RecordBatch::validate` for batches built by hand),
- C Data export (`export_column`, `export_record_batch` and the stream exporter return an error)
  and C Data import,
- the IPC writer (`write_batch` also rejects a batch whose schema differs from the writer's)
  and the IPC reader.

The IPC reader returns an error instead of guessing for:
- compressed bodies;
- delta dictionaries;
- big-endian streams;
- nested fields;
- Tensor messages;
- metadata versions before V4.

## Not supported

- Nested types (list, struct, map, union).
- IPC body compression.
- Delta dictionaries: the writer sends replacement dictionaries, and the reader rejects deltas.
- The IPC file format (`.arrow` with footer); only the stream format is supported.
- Big-endian hosts: the crate refuses to compile there.

Minimum supported Rust version: 1.75.

## Chunked writing

`ChunkedWriter` fills columns row by row and writes a batch to a sink each time a chunk fills,
so memory stays at one chunk. Full chunks are frozen without copying.

```rust
use rnanoarrow::{ChunkedTable, ChunkedWriter, DataType, Field, IpcStreamWriter, Schema};

let schema = Schema::new(vec![
    Field::new("t_ns", DataType::UInt64, false),
    Field::new("val", DataType::Float64, true),
]);
let table = ChunkedTable::new(schema.clone(), 1 << 16, vec![]).expect("supported schema");
let sink = IpcStreamWriter::try_new(std::fs::File::create("run.arrows")?, &schema)?;
let mut w = ChunkedWriter::new(table, sink);
for i in 0..10_000_000u64 {
    w.table.push(0, i);
    if i % 3 == 0 { w.table.push_null(1) } else { w.table.push(1, i as f64) }
    w.end_row()?;
}
w.finish()?; // writes the partial chunk and the end-of-stream marker
```

Use `spawn_sink(sink, depth)` to write on a background thread, and `BatchSink` to plug in your
own destination. Dictionary columns take their values once in `ChunkedTable::new`.

## Parquet (`parquet` feature)

`features = ["parquet"]` adds Parquet input and output.

It compiles vendored C++23, so it needs **GCC 12+ or clang 16+** (Apple clang 15+), measured: GCC 11
has no `if consteval`, clang 14 and 15 reject the vendored consteval initializers. Clang also needs a
C++ library with `std::byteswap` (libstdc++ 12+ or libc++ 16+). Clang 17 alone cannot build it
with libstdc++ 14+ (a clang 17 bug with the C++23 tuple-like `std::tuple` constructor); clang 16
and 18 can. MSVC is not tested.
The build script checks this first; an older default compiler (GCC 11 on Ubuntu
22.04, for example) stops the build with a message naming it. Pick another with `CXX`:

```bash
CXX=g++-13 cargo build --features parquet
```

or keep it for a project in `.cargo/config.toml` (`[env]` then `CXX = "g++-13"`). CI builds the floor
(GCC 12, clang 16) and checks that GCC 11, clang 15 and clang 17 (with libstdc++ 14) fail with that message (`cxx-floor` in `ci.yml`).

**Reading:** `parquet::ParquetReader` is an iterator of `RecordBatch`, one per row group, read
through [parquet2nanoarrow](https://github.com/yoavbendor/parquet2nanoarrow) (p2n, vendored). It takes
an optional column projection, and `parquet::read_parquet(path, columns)` returns the schema and all
batches at once. Dictionary-encoded string columns come back as plain `Utf8` (decoded). Scope:
top-level columns; S3 and GZIP are not built in.

```rust
use rnanoarrow::parquet::ParquetReader;

for batch in ParquetReader::open("run.parquet", Some(&["t_ns", "v"]))? {
    let batch = batch?; // one row group
    // ...
}
```

**Writing:** `parquet::ParquetWriter` is a `BatchSink`, a `BatchSink` that writes each batch as
one Parquet row group through [nanoarrow2parquet](https://github.com/yoavbendor/nanoarrow2parquet)
(n2p). Batches reach the C++ writer through the Arrow C Data interface, without a copy. ZSTD is
the default codec; dictionary columns are written as Parquet dictionary pages; the footer is
written by `finish`, `close`, or on drop.

```rust
use rnanoarrow::parquet::{ParquetOptions, ParquetWriter};
use rnanoarrow::{spawn_sink, ChunkedTable, ChunkedWriter};

let pq = ParquetWriter::create("run.parquet", &schema, ParquetOptions::default())?;
let mut w = ChunkedWriter::new(ChunkedTable::new(schema, 1 << 16, vec![])?, spawn_sink(pq, 4));
// ... push rows ...
w.finish()?.join()?; // last row group and the footer, written on the sink's thread
```

The feature compiles vendored C and C++ (`vendor/`, see `vendor/README.md`) with the `cc` crate:
it needs a C++23 compiler (GCC 12+ or clang 16+) and no CMake. Without the feature the crate stays
pure Rust.

## Tests
```
cargo test                                # pure Rust, including corrupt/truncated-stream fuzzing
cargo test --features c_nanoarrow_tests   # bidirectional vs bundled Apache C nanoarrow + nanoarrow_ipc
RNANOARROW_PYTHON=python3 cargo test --features parquet   # Parquet files read back by pyarrow (and duckdb if installed)
RNANOARROW_FUZZ_ITERS=1000000 cargo test --release --test hardening corrupted   # longer fuzz run
```
The oracle tests run these cycles:
- C -> rnanoarrow -> C over C Data, including batches sliced on the C side.
- rnanoarrow -> C, with FULL validation.
- A stream through the C IPC writer.
- IPC from rnanoarrow -> C reader and writer -> rnanoarrow zero-copy, covering dictionaries with
  nulls and dictionaries that change between batches.

The C IPC writer does not write dictionaries, so the legs that pass through it use the
6 non-dictionary columns.

The C sources in `tests/vendor` are test-only. Their license texts are in `tests/vendor`;
see `tests/vendor/NOTICE`.

License: Apache-2.0.
