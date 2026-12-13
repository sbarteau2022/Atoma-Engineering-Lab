fn main() {
    // v2/v3 runtime split: C++ rt_* engine (native/rt).
    // Contract: native/rt/rt_abi.h.
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_RT_ENGINE");
    if std::env::var_os("CARGO_FEATURE_RT_ENGINE").is_some() {
        let mut sources = vec![
            "native/rt/rt_engine.cpp",
            "native/rt/rt_sha256.cpp",
            "native/rt/rt_plan_validator.cpp",
            "native/rt/rt_page_pool.cpp",
            "native/rt/rt_snapshot_store.cpp",
            "native/rt/rt_embed_pool.cpp",
            "native/rt/rt_attention_reference.cpp",
            "native/rt/rt_reference_executor.cpp",
            "native/rt/rt_position.cpp",
        ];
        println!("cargo:rerun-if-changed=native/rt");

        println!("cargo:rerun-if-env-changed=CARGO_FEATURE_RT_MLX");
        println!("cargo:rerun-if-env-changed=MLX_ROOT");
        let rt_mlx = std::env::var_os("CARGO_FEATURE_RT_MLX").is_some();
        let mlx_root = std::env::var_os("MLX_ROOT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("vendor/mlx"));
        if rt_mlx {
            sources.push("native/rt/rt_mlx_executor.cpp");
            sources.push("native/rt/rt_mlx_model_executor.cpp");
            sources.push("native/rt/rt_paged_sdpa.cpp");
            if cfg!(target_os = "macos") {
                sources.push("native/rt/rt_metal4_tensorops.mm");
                println!("cargo:rustc-link-lib=framework=Metal");
                println!("cargo:rustc-link-lib=framework=Foundation");
            }
        }

        let mut build = cc::Build::new();
        build
            .cpp(true)
            .files(&sources)
            .include("native/rt")
            .flag("-std=c++20")
            .flag_if_supported("-Wall")
            .flag_if_supported("-Wextra");
        if rt_mlx {
            let mlx_root = mlx_root
                .canonicalize()
                .expect("rt-mlx: install native MLX SDK in vendor/mlx or set MLX_ROOT");
            assert!(
                mlx_root.join("include/mlx/mlx.h").is_file(),
                "rt-mlx: MLX headers missing under {}",
                mlx_root.display()
            );
            assert!(
                mlx_root.join("lib/libmlx.dylib").is_file(),
                "rt-mlx: native MLX library missing under {}",
                mlx_root.display()
            );
            build
                .define("RT_HAVE_MLX_EXECUTOR", None)
                .flag("-isystem")
                .flag(mlx_root.join("include").to_str().expect("MLX_ROOT is not UTF-8"));
            println!("cargo:rustc-link-search=native={}", mlx_root.join("lib").display());
            println!("cargo:rustc-link-lib=dylib=mlx");
            println!(
                "cargo:rustc-link-arg=-Wl,-rpath,{}",
                mlx_root.join("lib").display()
            );
        }
        build.compile("rs_rt_engine");
    }
}
