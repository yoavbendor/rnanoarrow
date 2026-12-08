// Licensed under the Apache License, Version 2.0.
//
// Native code is only compiled when a feature asks for it; the default build is pure Rust.
//
// - `parquet`: bundled nanoarrow2parquet (C++23) + nanoarrow (C) + nanom headers, linked against
//   zstd from the `zstd-sys` crate. Exposes `rnanoarrow::parquet`.
// - `c_nanoarrow_tests`: bundled nanoarrow + nanoarrow_ipc + flatcc + tests/c_harness.c, used only
//   as an interoperability oracle by the integration tests.
//
// All bundled nanoarrow symbols are prefixed (NANOARROW_NAMESPACE) so they cannot clash with another
// copy of nanoarrow linked into the same binary.

fn main() {
    #[cfg(any(feature = "parquet", feature = "c_nanoarrow_tests"))]
    native::build();
}

#[cfg(any(feature = "parquet", feature = "c_nanoarrow_tests"))]
mod native {
    const NS: &str = "RNanoArrow";

    pub fn build() {
        println!("cargo:rerun-if-changed=vendor");
        let mut c = cc::Build::new();
        c.include("vendor/nanoarrow")
            .define("NANOARROW_NAMESPACE", NS)
            .warnings(false)
            .file("vendor/nanoarrow/nanoarrow.c");
        #[cfg(feature = "c_nanoarrow_tests")]
        {
            println!("cargo:rerun-if-changed=tests/c_harness.c");
            println!("cargo:rerun-if-changed=tests/vendor");
            c.include("tests/vendor")
                .file("tests/vendor/nanoarrow_ipc.c")
                .file("tests/vendor/flatcc.c")
                .file("tests/c_harness.c");
        }
        c.compile("rnanoarrow_c");

        #[cfg(feature = "parquet")]
        {
            let zstd_include = std::env::var("DEP_ZSTD_INCLUDE")
                .expect("zstd-sys must export its include directory (DEP_ZSTD_INCLUDE)");
            let mut cpp = cc::Build::new();
            cpp.cpp(true)
                .std("c++23")
                .include("vendor/nanoarrow")
                .include("vendor/n2p/include")
                .include("vendor/n2p/src")
                .include("vendor/nanom/include")
                .include(zstd_include)
                .define("NANOARROW_NAMESPACE", NS)
                .warnings(false)
                .file("vendor/n2p/src/writer.cpp")
                .compile("rnanoarrow_n2p");
        }
    }
}
