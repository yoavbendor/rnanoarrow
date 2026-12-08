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

## Tests
```
cargo test                                # pure Rust, including corrupt/truncated-stream fuzzing
cargo test --features c_nanoarrow_tests   # bidirectional vs bundled Apache C nanoarrow + nanoarrow_ipc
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
