# Vendored C and C++ sources

Compiled by `build.rs` only when the `parquet` feature (or the `c_nanoarrow_tests` test feature)
is on. The default build is pure Rust and compiles nothing from here.

| Directory | Project | Version | License |
| --- | --- | --- | --- |
| `nanoarrow/` | Apache Arrow nanoarrow, `nanoarrow.c` + `nanoarrow/nanoarrow.h` (bundled build) | 0.9.0-SNAPSHOT | Apache 2.0: `nanoarrow/LICENSE.txt`, `nanoarrow/NOTICE.txt` |
| `n2p/` | nanoarrow2parquet (https://github.com/yoavbendor/nanoarrow2parquet), `src/` and the public header | commit da4ba63 | Apache 2.0: `n2p/LICENSE`, `n2p/NOTICE` |
| `p2n/` | parquet2nanoarrow (https://github.com/yoavbendor/parquet2nanoarrow), `src/` (all files, including `s3_source.cpp`, see below) and `include/` | commit f65ae3c | Apache 2.0: `p2n/LICENSE`, `p2n/NOTICE` |
| `nanom/` | nanom, the header closure of n2p and p2n | commit 181cfad | Apache 2.0: `nanom/LICENSE`, `nanom/NOTICE` |

The files are copied unchanged. `nanom/` contains the headers that `n2p/` and `p2n/` include (their
include closure) at one commit. nanom 181cfad is the one both were checked against: p2n's own ctest
passes against it, and nanoarrow2parquet's own ctest passes against it on its checkout a5461a8 (the
vendored `n2p/` is da4ba63, so that writer is only covered by this crate's tests). `p2n/src/s3_source.cpp` is compiled too, without
`P2N_HAVE_S3` and `P2N_HAVE_ZLIB`: it then defines only the `s3://` fallbacks and needs no curl.
nanoarrow is compiled with `NANOARROW_NAMESPACE=RNanoArrow`, so
its symbols cannot clash with another copy of nanoarrow linked into the same program. zstd comes
from the `zstd-sys` crate.

To refresh n2p: copy `src/{writer.cpp,compress.hpp,parquet_types.hpp,rle_bitpack.hpp}` and
`include/nanoarrow2parquet/nanoarrow2parquet.h` from the n2p checkout and update the commit above.

To refresh p2n: copy `LICENSE`, `NOTICE`, `include/parquet2nanoarrow/*` and `src/*` (all files,
including `s3_source.cpp`) from the p2n checkout, update the commit above, and re-check the nanom
closure against the pinned nanom commit.
