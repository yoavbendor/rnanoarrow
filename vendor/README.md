# Vendored C and C++ sources

Compiled by `build.rs` only when the `parquet` feature (or the `c_nanoarrow_tests` test feature)
is on. The default build is pure Rust and compiles nothing from here.

| Directory | Project | Version | License |
| --- | --- | --- | --- |
| `nanoarrow/` | Apache Arrow nanoarrow, `nanoarrow.c` + `nanoarrow/nanoarrow.h` (bundled build) | 0.9.0-SNAPSHOT | Apache 2.0: `nanoarrow/LICENSE.txt`, `nanoarrow/NOTICE.txt` |
| `n2p/` | nanoarrow2parquet (https://github.com/yoavbendor/nanoarrow2parquet), `src/` and the public header | commit da4ba63 | Apache 2.0: `n2p/LICENSE`, `n2p/NOTICE` |
| `nanom/` | nanom, the header subset n2p includes | commit 16f8ec1 | Apache 2.0: `nanom/LICENSE`, `nanom/NOTICE` |

The files are copied unchanged. nanoarrow is compiled with `NANOARROW_NAMESPACE=RNanoArrow`, so
its symbols cannot clash with another copy of nanoarrow linked into the same program. zstd comes
from the `zstd-sys` crate.

To refresh n2p: copy `src/{writer.cpp,compress.hpp,parquet_types.hpp,rle_bitpack.hpp}` and
`include/nanoarrow2parquet/nanoarrow2parquet.h` from the n2p checkout and update the commit above.
