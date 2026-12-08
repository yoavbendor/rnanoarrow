# rnanoarrow

Tiny, zero-dependency, stable-Rust Arrow library modeled on Apache C `nanoarrow`.

- 64-byte aligned `Buffer64` / `Vec64<T>` (O(1) freeze, slice, clone)
- Arrow C Data / Stream ABI: zero-copy export and import
- Arrow IPC stream writer and zero-copy reader (`.arrows`), with dictionaries
- Types: ints 8-64, f32/f64, bool, utf8/binary (+large), fixed-size binary, dictionary

Not supported: nested types, compression, IPC file format, C-side dictionary *writing* is a nanoarrow limitation.

## Tests
```
cargo test                                # pure Rust
cargo test --features c_nanoarrow_tests   # bidirectional vs bundled Apache C nanoarrow + nanoarrow_ipc
```
Oracle cycles: C -> rnanoarrow -> C (C Data), rnanoarrow -> C (FULL validation), stream via C IPC writer, IPC rnanoarrow -> C reader/writer -> rnanoarrow zero-copy. The C IPC writer rejects dictionaries, so those legs use the 6 non-dictionary columns.

License: Apache-2.0.
