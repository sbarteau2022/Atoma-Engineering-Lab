//! The run path to MLX's library, which `om-engine-sys` found at build time
//! and reports to its dependents.

fn main() {
    let lib = std::env::var("DEP_OM_RT_MLX_LIB").unwrap_or_else(|_| {
        panic!(
            "parity build: om-engine-sys did not report where MLX's library is \
             (DEP_OM_RT_MLX_LIB=unset); it does when built with its `mlx` feature"
        )
    });
    println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");
}
