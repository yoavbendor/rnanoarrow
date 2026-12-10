// Licensed under the Apache License, Version 2.0.
//
// Native code is only compiled when a feature asks for it; the default build is pure Rust.
//
// - `parquet`: bundled nanoarrow2parquet (writer) and parquet2nanoarrow (reader), both C++23, plus
//   nanoarrow (C) and nanom headers, linked against zstd from the `zstd-sys` crate. Exposes
//   `rnanoarrow::parquet`.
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
            check_cxx23();
            let zstd_include = std::env::var("DEP_ZSTD_INCLUDE")
                .expect("zstd-sys must export its include directory (DEP_ZSTD_INCLUDE)");
            let mut cpp = cc::Build::new();
            cpp.cpp(true);
            cpp.std(cxx_std(&cpp))
                .include("vendor/nanoarrow")
                .include("vendor/n2p/include")
                .include("vendor/n2p/src")
                .include("vendor/nanom/include")
                .include(&zstd_include)
                .define("NANOARROW_NAMESPACE", NS)
                .warnings(false)
                .file("vendor/n2p/src/writer.cpp")
                .compile("rnanoarrow_n2p");

            // parquet2nanoarrow reader (C++23). Built without zlib (P2N_HAVE_ZLIB) and without S3
            // (P2N_HAVE_S3): s3_source.cpp then only defines the s3:// fallbacks, with no curl use.
            let mut p2n = cc::Build::new();
            p2n.cpp(true);
            p2n.std(cxx_std(&p2n))
                .include("vendor/nanoarrow")
                .include("vendor/p2n/include")
                .include("vendor/p2n/src")
                .include("vendor/nanom/include")
                .include(&zstd_include)
                .define("NANOARROW_NAMESPACE", NS)
                .warnings(false);
            for f in [
                "buffer_pool",
                "c_api",
                "column_reader",
                "mapped_file",
                "nested",
                "reader",
                "s3_source",
                "schema",
            ] {
                p2n.file(format!("vendor/p2n/src/{f}.cpp"));
            }
            p2n.compile("rnanoarrow_p2n");
        }
    }

    /// `-std=c++2b`, not `c++23`: the same standard, and the spelling GCC 11+ and clang 13+ accept
    /// (clang takes `c++23` only from 17), so the floor is set by the code, not by the flag.
    #[cfg(feature = "parquet")]
    fn cxx_std(b: &cc::Build) -> &'static str {
        if b.get_compiler().is_like_msvc() {
            "c++23"
        } else {
            "c++2b"
        }
    }

    /// The C++23 the bundled parquet code needs (`if consteval`, `std::byteswap`), probed before the
    /// real build so an older compiler fails with one message that says what to do, not pages of
    /// parse errors. Minimums, measured: GCC 12, clang 16 (Apple clang 15). MSVC is not tested.
    #[cfg(feature = "parquet")]
    fn check_cxx23() {
        // The version gate is what the vendored code needs, measured: clang 14 and 15 reject nanom's
        // consteval member initializers, GCC 11 rejects `if consteval`, and clang 17 (only 17) rejects
        // libstdc++ 14's C++23 tuple-like std::tuple constructor that nanom's field tuples reach. The feature lines catch an
        // old C++ library under a new compiler (clang on GCC 11's libstdc++ has no std::byteswap).
        const PROBE: &str = "#include <bit>\n#include <cstdint>\n\
            #if defined(__apple_build_version__)\n\
            #if __clang_major__ < 15\n#error \"Apple clang < 15\"\n#endif\n\
            #elif defined(__clang__)\n\
            #if __clang_major__ < 16\n#error \"clang < 16\"\n#endif\n\
            #if __clang_major__ == 17 && defined(_GLIBCXX_RELEASE) && _GLIBCXX_RELEASE >= 14\n\
            #error \"clang 17 with libstdc++ 14+\"\n#endif\n\
            #elif defined(__GNUC__)\n\
            #if __GNUC__ < 12\n#error \"GCC < 12\"\n#endif\n\
            #endif\n\
            constexpr int f() { if consteval { return 1; } else { return 0; } }\n\
            static_assert(f() == 1);\n\
            std::uint32_t g(std::uint32_t x) { return std::byteswap(x); }\n";
        let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
        let src = out.join("cxx23_probe.cpp");
        std::fs::write(&src, PROBE).expect("write the C++23 probe");
        let mut b = cc::Build::new();
        b.cpp(true);
        b.std(cxx_std(&b)).cargo_metadata(false).warnings(false).file(&src);
        if b.try_compile("rnanoarrow_cxx23_probe").is_ok() {
            return;
        }
        let cxx = b.get_compiler();
        let version = std::process::Command::new(cxx.path())
            .arg("--version")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|v| v.lines().next().map(str::to_string))
            .unwrap_or_else(|| "version unknown".to_string());
        println!(
            "cargo:warning=rnanoarrow (feature parquet) needs C++23: GCC >= 12 or clang >= 16; `{}` \
             cannot build it. Set CXX, e.g. CXX=g++-13",
            cxx.path().display()
        );
        panic!(
            "\n\nrnanoarrow's `parquet` feature needs a C++23 compiler: GCC >= 12 or clang >= 16 \
             (Apple clang >= 15), with a C++ library that has `std::byteswap` (libstdc++ 12+). \
             Clang 17 cannot build it with libstdc++ 14 or newer: use clang 16 or 18+.\n\
             The C++ compiler found was `{}` ({version}), and it cannot build them.\n\
             Choose a newer one with the CXX environment variable, for example:\n    \
             CXX=g++-13 cargo build\n\
             or, to keep it for this project, in .cargo/config.toml:\n    \
             [env]\n    CXX = \"g++-13\"\n\
             (CXX_<target triple> sets it for one target only.)\n\n",
            cxx.path().display()
        );
    }
}
