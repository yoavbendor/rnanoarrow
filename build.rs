// Licensed under the Apache License, Version 2.0.

fn main() {
    #[cfg(feature = "c_nanoarrow_tests")]
    {
        println!("cargo:rerun-if-changed=tests/c_harness.c");
        println!("cargo:rerun-if-changed=tests/vendor/nanoarrow.c");
        println!("cargo:rerun-if-changed=tests/vendor/nanoarrow_ipc.c");
        println!("cargo:rerun-if-changed=tests/vendor/flatcc.c");
        cc::Build::new()
            .include("tests/vendor")
            .file("tests/vendor/nanoarrow.c")
            .file("tests/vendor/nanoarrow_ipc.c")
            .file("tests/vendor/flatcc.c")
            .file("tests/c_harness.c")
            .warnings(false)
            .compile("cnanoarrow_harness");
    }
}
