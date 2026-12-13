//! With the `mlx` feature, the run path to MLX's library, which
//! `om-engine-sys` found at build time and reports to its dependents. Without
//! it this does nothing.

fn main() {
    if std::env::var_os("CARGO_FEATURE_MLX").is_none() {
        return;
    }
    let lib = std::env::var("DEP_OM_RT_MLX_LIB").unwrap_or_else(|_| {
        panic!(
            "om-core build: om-engine-sys did not report where MLX's library is \
             (DEP_OM_RT_MLX_LIB=unset); it does when built with its `mlx` feature"
        )
    });
    println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");
}
