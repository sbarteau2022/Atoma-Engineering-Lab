// Intake IR-A-SCHED-01, stage I2: compile the unchanged C++ core that the source's
// build.rs compiles for the default feature set (its list, without the MLX files),
// from the sandbox copy in sandbox/engine-core (same commit, manifest-verified).
fn main() {
    let dir = "../../engine-core/native/rt";
    let sources = [
        "rt_engine.cpp",
        "rt_sha256.cpp",
        "rt_plan_validator.cpp",
        "rt_page_pool.cpp",
        "rt_snapshot_store.cpp",
        "rt_embed_pool.cpp",
        "rt_attention_reference.cpp",
        "rt_reference_executor.cpp",
        "rt_position.cpp",
    ];
    println!("cargo:rerun-if-changed={dir}");
    let files: Vec<String> = sources.iter().map(|s| format!("{dir}/{s}")).collect();
    cc::Build::new()
        .cpp(true)
        .files(&files)
        .include(dir)
        .flag("-std=c++20")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .compile("rs_rt_engine");
}
