//! Compiles the part of `native/rt` this crate binds: the hardware probe
//! (machine and accelerator), a report of how the compiler laid out the
//! descriptors of `rt_abi.h` (which the Rust mirror is checked against), and
//! the engine shell with the CPU reference executor (`crate::engine`; packet
//! P2-37). By default the portable C++ only. With the `mlx` feature the MLX
//! executor is compiled in (`RT_HAVE_MLX_EXECUTOR`) and MLX's C++ library is
//! linked from `OM_MLX_ROOT`; a missing or wrong `OM_MLX_ROOT` stops the build
//! with the path it looked at. `RT_TESTING` is never defined.
//!
//! It also states what it compiled (`ENGINE_BUILD`, packet INT-3): a digest
//! of every file handed to the compiler and of every header those include,
//! and the switches. A calibration store is filed under a digest of it, and cargo
//! reruns this script when one of those files changes.
//!
//! Provenance: written in this repository: the hardware probe binding of
//! ONE_MIND.md §3.4.3 and §3.4.4, added with AtomaIntelligence (2026-12-12)
//! and extended by packets P2-15 and P2-37. It binds the C ABI of
//! `native/rt`, which is carried under record IR-A-ENG-01 (§4.6) and has its
//! own provenance there. No Rust source file is carried.

use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::PathBuf;

use std::path::Path;

/// The MLX executor's files (`mlx` feature only). The paged decode kernels are
/// Metal; off macOS `rt_paged_sdpa_portable.cpp` answers the same header and
/// refuses every shape by name (packet PORT-0).
const MLX_METAL: &[&str] = &["rt_mlx_model_executor.cpp", "rt_paged_sdpa.cpp"];
/// Off macOS: the executor, the paged read's refusal, and the accelerator
/// record of the build's MLX device (packet PORT-1).
const MLX_PORTABLE: &[&str] = &[
    "rt_mlx_model_executor.cpp",
    "rt_paged_sdpa_portable.cpp",
    "rt_accel_mlx.cpp",
];

/// The name of a library that does not exist: linked under
/// `OM_MLX_RUST_CHECK_ONLY` so that only a type check can finish.
const CHECK_ONLY_LIB: &str = "om_mlx_rust_check_only_cannot_link";
/// The same for a build of clippy's, which has no C++ to link.
const LINT_ONLY_LIB: &str = "om_engine_lint_only_cannot_link";

/// Whether this script runs for `cargo clippy`. Clippy reads Rust and links
/// nothing, so the C++ is not compiled for it. Cargo names the wrapper to the
/// build script of a workspace member only, and keeps what it builds under a
/// wrapper apart from what it builds without: no test and no program can get
/// this build, and if one did, its link would stop at `LINT_ONLY_LIB`.
fn lint_only() -> bool {
    std::env::var_os("RUSTC_WORKSPACE_WRAPPER")
        .is_some_and(|w| Path::new(&w).file_stem() == Some("clippy-driver".as_ref()))
}

fn target_is_macos() -> bool {
    std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
}

/// MLX's shared library as the target names it.
fn mlx_lib_file() -> &'static str {
    if target_is_macos() {
        "lib/libmlx.dylib"
    } else {
        "lib/libmlx.so"
    }
}

/// The device the MLX arrays live on (packets PORT-0 and PORT-2,
/// `native/rt/rt_mlx_device.h`).
#[derive(Clone, Copy, PartialEq)]
enum MlxDevice {
    Metal,
    Cpu,
    Cuda,
}

/// macOS is Metal and takes no setting. Everywhere else `OM_MLX_DEVICE` must
/// name it: `cpu` or `cuda`. Nothing is guessed.
fn mlx_device() -> MlxDevice {
    println!("cargo:rerun-if-env-changed=OM_MLX_DEVICE");
    let device = std::env::var("OM_MLX_DEVICE").ok();
    if target_is_macos() {
        assert!(
            device.is_none() || device.as_deref() == Some("metal"),
            "om-engine-sys build: on macOS the MLX device is Metal (OM_MLX_DEVICE={})",
            device.unwrap_or_default()
        );
        return MlxDevice::Metal;
    }
    match device.as_deref() {
        Some("cpu") => MlxDevice::Cpu,
        Some("cuda") => MlxDevice::Cuda,
        other => panic!(
            "om-engine-sys build: an MLX build off macOS needs OM_MLX_DEVICE=cpu or cuda \
             (OM_MLX_DEVICE={})",
            other.unwrap_or("unset")
        ),
    }
}

/// Where MLX's headers and library are, when the `mlx` feature is on.
///
/// `OM_MLX_RUST_CHECK_ONLY=1` (with `OM_MLX_ROOT` unset) is for a machine
/// without MLX that must still type-check the Rust behind the `mlx` feature
/// (`cargo check`/`clippy`; the cloud gate). The MLX C++ is then not
/// compiled, and the crate is told to link a library that does not exist,
/// so any build that links (a test binary, `om-server`) stops at the linker
/// naming it. A build holding the feature without the executor can never
/// run.
fn mlx_root() -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed=OM_MLX_ROOT");
    println!("cargo:rerun-if-env-changed=OM_MLX_RUST_CHECK_ONLY");
    std::env::var_os("CARGO_FEATURE_MLX")?;
    if std::env::var_os("OM_MLX_ROOT").is_none()
        && std::env::var("OM_MLX_RUST_CHECK_ONLY").as_deref() == Ok("1")
    {
        println!(
            "cargo:warning=om-engine-sys: OM_MLX_RUST_CHECK_ONLY=1: the MLX executor is not \
             compiled and this build cannot link (lib{CHECK_ONLY_LIB}); type check only"
        );
        println!("cargo:rustc-link-lib=dylib={CHECK_ONLY_LIB}");
        // Read by the dependents' build scripts (DEP_OM_RT_MLX_CHECK_ONLY),
        // which then set no run path to a library there is none of.
        println!("cargo:mlx_check_only=1");
        return None;
    }
    let Some(root) = std::env::var_os("OM_MLX_ROOT") else {
        panic!(
            "om-engine-sys build: the `mlx` feature needs OM_MLX_ROOT, a directory holding \
             include/mlx/mlx.h and {} (OM_MLX_ROOT=unset)",
            mlx_lib_file()
        );
    };
    let root = PathBuf::from(root);
    for part in ["include/mlx/mlx.h", mlx_lib_file()] {
        let p = root.join(part);
        assert!(
            p.is_file(),
            "om-engine-sys build: OM_MLX_ROOT does not hold MLX's C++ library (missing={})",
            p.display()
        );
    }
    assert!(
        root.to_str().is_some(),
        "om-engine-sys build: OM_MLX_ROOT is not UTF-8 and cannot be passed to the compiler \
         (OM_MLX_ROOT={})",
        root.display()
    );
    Some(root)
}

/// `compiled` and every file they include by quotes, followed through. A
/// quoted name is looked for beside the including file and in `rt`, the one
/// include directory of this repository; MLX's own headers are
/// digested as a tree. Any other name that resolves to no file stops the
/// build: the manifest would miss it.
fn with_headers(compiled: Vec<PathBuf>, rt: &Path) -> BTreeSet<PathBuf> {
    let mut pending = compiled;
    let mut seen = BTreeSet::new();
    while let Some(file) = pending.pop() {
        let file = file
            .canonicalize()
            .unwrap_or_else(|e| panic!("om-engine-sys build: {} ({e})", file.display()));
        if seen.contains(&file) {
            continue;
        }
        let text = std::fs::read_to_string(&file)
            .unwrap_or_else(|e| panic!("om-engine-sys build: {} ({e})", file.display()));
        let dir = file.parent().expect("a file has a directory");
        for line in text.lines() {
            let Some(name) = line
                .trim_start()
                .strip_prefix('#')
                .and_then(|l| l.trim_start().strip_prefix("include"))
                .and_then(|l| l.trim_start().strip_prefix('"'))
                .and_then(|l| l.split('"').next())
            else {
                continue;
            };
            match [dir.join(name), rt.join(name)]
                .into_iter()
                .find(|p| p.is_file())
            {
                Some(header) => pending.push(header),
                None => assert!(
                    name.starts_with("mlx/") || name.starts_with("metal_cpp/"),
                    "om-engine-sys build: {} includes {name}, which is not in {}",
                    file.display(),
                    rt.display()
                ),
            }
        }
        seen.insert(file);
    }
    seen
}

/// The SHA-256 of every file under `dir`, by its path there, in order; of
/// nothing when there is no such directory.
fn tree(dir: &Path) -> Vec<u8> {
    let mut pending = vec![dir.to_path_buf()];
    let mut files = BTreeSet::new();
    while let Some(path) = pending.pop() {
        if path.is_file() {
            files.insert(path);
        } else if path.exists() || path != dir {
            let list = std::fs::read_dir(&path)
                .unwrap_or_else(|e| panic!("om-engine-sys build: {} ({e})", path.display()));
            pending.extend(list.map(|f| f.expect("a directory entry").path()));
        }
    }
    let mut all = Sha256::new();
    for path in files {
        let name = path.strip_prefix(dir).expect("under the directory");
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("om-engine-sys build: {} ({e})", path.display()));
        all.update(Sha256::digest(name.to_str().expect("UTF-8")));
        all.update(Sha256::digest(bytes));
    }
    all.finalize().to_vec()
}

/// What the executor holds MLX's files at run time to (`mlx_library_refusal`): `<SHA-256> <name>`, for
/// the library, what else lies beside it to be loaded, and the wheel's side libraries.
fn mlx_files(root: &Path) -> String {
    let inside = |dir: &str| {
        let entries = std::fs::read_dir(root.join(dir)).into_iter().flatten();
        entries.map(|f| f.expect("a directory entry").path())
    };
    let mut files: Vec<PathBuf> = inside("lib")
        .filter(|f| {
            f.extension()
                .is_some_and(|e| e == "so" || e == "dylib" || e == "metallib")
        })
        .chain(inside("../mlx_cpu.libs"))
        .collect();
    files.sort();
    let one = |path: &PathBuf| {
        let name = path.file_name().unwrap().to_str().expect("UTF-8");
        assert!(
            !name.contains(' '),
            "om-engine-sys build: a space in {name}"
        );
        let digest = Sha256::digest(std::fs::read(path).expect("a library file"));
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        format!("{hex} {name} ")
    };
    files.iter().map(one).collect()
}

/// Writes `$OUT_DIR/engine_build.rs`, the value of `ENGINE_BUILD`: the named
/// SHA-256 of each of `compiled` and their headers (paths from the repository
/// root), of MLX's version header, its library and all it installs with them
/// when MLX is linked, and the switches: the target, the compiler's own version text, and the
/// arguments every C++ file gets. The arguments name no directory of this checkout.
fn write_engine_build(compiled: Vec<PathBuf>, mlx: Option<&Path>, compiler: &cc::Tool) {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let rt = manifest.join("../../native/rt");
    let repo = manifest
        .join("../..")
        .canonicalize()
        .expect("the repository root");
    let mut parts = Vec::new();
    let mut file = |name: String, path: &Path| {
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes = std::fs::read(path)
            .unwrap_or_else(|e| panic!("om-engine-sys build: {} ({e})", path.display()));
        parts.push(format!(
            "({name:?}, &{:?})",
            Sha256::digest(bytes).as_slice()
        ));
    };
    for path in with_headers(compiled, &rt) {
        let name = path.strip_prefix(&repo).expect("inside the repository");
        file(name.to_str().expect("UTF-8").to_owned(), &path);
    }
    if let Some(root) = mlx {
        file("mlx/version.h".into(), &root.join("include/mlx/version.h"));
        file("mlx/library".into(), &root.join(mlx_lib_file()));
        // Beside the library: its shaders on macOS; off it the wheel's own BLAS and what that needs.
        for (name, dir) in [
            ("mlx/headers", root.join("include")),
            ("mlx/lib", root.join("lib")),
            ("mlx/libs", root.join("../mlx_cpu.libs")),
        ] {
            // Cargo takes a watched path that is not there as changed on every build.
            if dir.exists() {
                println!("cargo:rerun-if-changed={}", dir.display());
            }
            parts.push(format!("({name:?}, &{:?})", tree(&dir)));
        }
    }
    let version = std::process::Command::new(compiler.path())
        .arg("--version")
        .output()
        .expect("the C++ compiler answers --version");
    assert!(
        version.status.success(),
        "om-engine-sys build: {} --version failed",
        compiler.path().display()
    );
    let mut args = String::new();
    for arg in compiler.args() {
        args += &arg
            .to_string_lossy()
            .replace(env!("CARGO_MANIFEST_DIR"), "<crate>");
        args.push('\n');
    }
    let target = std::env::var("TARGET").expect("cargo sets TARGET");
    for (name, value) in [
        ("switch/target", target.as_str()),
        (
            "switch/compiler",
            &*String::from_utf8_lossy(&version.stdout),
        ),
        ("switch/compiler-args", &args),
    ] {
        parts.push(format!("({name:?}, {value:?}.as_bytes())"));
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    std::fs::write(
        out.join("engine_build.rs"),
        format!("&[{}]", parts.join(",\n")),
    )
    .expect("OUT_DIR is writable");
}

fn main() {
    let rt = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/rt");
    // The engine shell and the reference executor: the files
    // `native/rt/tests/run_tests.sh` links for its engine tests.
    const ENGINE: &[&str] = &[
        "rt_engine.cpp",
        "rt_sha256.cpp",
        "rt_content_tag.cpp",
        "rt_plan_validator.cpp",
        "rt_page_pool.cpp",
        "rt_snapshot_store.cpp",
        "rt_attention_reference.cpp",
        "rt_reference_executor.cpp",
        "rt_position.cpp",
    ];
    let mlx = mlx_root();
    let device = mlx.as_ref().map(|_| mlx_device());
    let mlx_cpu = device == Some(MlxDevice::Cpu);
    let mlx_cuda = device == Some(MlxDevice::Cuda);
    // The Rust side reads the device too: `COLLECT_DEADLINE` is longer on
    // MLX's CPU backend, and `PAGED_DECODE_BUILT` is false off Metal (engine.rs).
    println!("cargo::rustc-check-cfg=cfg(om_mlx_cpu)");
    println!("cargo::rustc-check-cfg=cfg(om_mlx_cuda)");
    if mlx_cpu {
        println!("cargo:rustc-cfg=om_mlx_cpu");
    }
    if mlx_cuda {
        println!("cargo:rustc-cfg=om_mlx_cuda");
    }
    // Every C++ file of this crate is compiled through this one builder, and
    // the MLX define is set here and nowhere else. The pools and the engine
    // change shape with it, and the probe (rt_substrate.cpp) states which
    // backends the build holds under it: om-intel's selection refuses a
    // backend the probe does not name (H-KERNEL-01). When the probe was
    // compiled apart without the define, a build holding the MLX executor
    // reported backends=reference and no model could be served on MLX
    // (found on the M1, 2026-12-18, evidence commit 34d0c98).
    // `tests/mlx_define.rs` holds this to one site.
    let native = || {
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .std("c++20")
            .include(&rt)
            .warnings(true)
            .extra_warnings(true)
            .warnings_into_errors(true);
        // The C++ library checks its containers' bounds by itself only at -O0 (libstdc++ of GCC 15) or
        // never, and the dev profile builds this crate at -O1 (Cargo.toml): ask for the checks by name
        // (libstdc++'s, then libc++'s), so an overrun aborts in the tests. Not in a release: they cost
        // 4.3% of a reference step (fix ESY-9; sandbox/crate-audit/om-engine-sys/step_time.cpp).
        if std::env::var("PROFILE").as_deref() == Ok("debug") {
            build.define("_GLIBCXX_ASSERTIONS", None);
            build.define("_LIBCPP_HARDENING_MODE", "_LIBCPP_HARDENING_MODE_FAST");
        }
        // Every profile: a smashed stack or an overrun of a C buffer aborts, and a local without a value
        // is zero. Each costs under 1% of a reference step; -fno-delete-null-pointer-checks,
        // -fno-strict-overflow and -fno-strict-aliasing did not stay under it. A compiler that lacks one
        // leaves it out; `switch/compiler-args` states what was taken.
        for flag in [
            "-fstack-protector-strong",
            "-fstack-clash-protection",
            "-ftrivial-auto-var-init=zero",
            "-fstrict-flex-arrays=3",
        ] {
            // Apple's clang takes -fstack-clash-protection when probed but ignores it for arm64 and
            // says so as a warning, which -Werror turns into a failed build (seen on the owner's M1,
            // 2026-12-25): the probe cannot tell, so it is left out on Apple's targets.
            if flag == "-fstack-clash-protection"
                && std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple")
            {
                continue;
            }
            build.flag_if_supported(flag);
        }
        // glibc's checked C functions, which need optimization. Apple's headers have their own on. GCC
        // before 12 has no level 3: glibc then takes 2 and says so in a warning, which is no error.
        if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu")
            && std::env::var("OPT_LEVEL").as_deref() != Ok("0")
        {
            build.flag("-Wno-error=cpp").define("_FORTIFY_SOURCE", "3");
        }
        if mlx.is_some() {
            build.define("RT_HAVE_MLX_EXECUTOR", None);
        }
        if mlx_cpu {
            build.define("RT_MLX_DEVICE_CPU", None);
        }
        if mlx_cuda {
            build.define("RT_MLX_DEVICE_CUDA", None);
        }
        build
    };
    let lint = lint_only();
    if lint {
        println!("cargo:rustc-link-lib=dylib={LINT_ONLY_LIB}");
    }
    let compile = |build: &mut cc::Build, library: &str| {
        if !lint {
            build.compile(library);
        }
    };
    // Every file handed to the compiler, for `ENGINE_BUILD`.
    let substrate = rt.join("rt_substrate.cpp");
    let mut compiled = vec![substrate.clone()];
    compile(native().file(substrate), "om_rt_substrate");
    let mut engine = native();
    engine.flag("-pthread");
    for f in ENGINE {
        compiled.push(rt.join(f));
        engine.file(rt.join(f));
    }
    if let Some(root) = &mlx {
        engine.flag("-isystem");
        engine.flag(root.join("include").to_str().expect("checked in mlx_root"));
        let files = if target_is_macos() {
            MLX_METAL
        } else {
            MLX_PORTABLE
        };
        for f in files {
            compiled.push(rt.join(f));
            engine.file(rt.join(f));
        }
        engine.define("RT_MLX_FILES", &*format!("\"{}\"", mlx_files(root)));
        let lib = root.join("lib");
        println!("cargo:rustc-link-search=native={}", lib.display());
        println!("cargo:rustc-link-lib=dylib=mlx");
        if target_is_macos() {
            println!("cargo:rustc-link-lib=framework=Accelerate");
        }
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
        println!("cargo:mlx_lib={}", lib.display());
    }
    compile(&mut engine, "om_rt_engine");
    let layout = Path::new(env!("CARGO_MANIFEST_DIR")).join("native/abi_layout.cpp");
    compiled.push(layout.clone());
    compile(native().file(layout), "om_abi_layout");
    // On macOS the accelerator half of the hardware record is Objective-C++
    // over Metal, compiled on its own so its flag reaches no C++ file.
    // Off macOS a build with the MLX executor states its MLX device
    // (rt_accel_mlx.cpp, in MLX_PORTABLE); any other build answers
    // RT_UNSUPPORTED from rt_substrate.cpp.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        compiled.push(rt.join("rt_accel_metal.mm"));
        compile(
            native()
                .file(rt.join("rt_accel_metal.mm"))
                .flag("-fobjc-arc"),
            "om_rt_accel_metal",
        );
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=objc");
    }
    // Packet T-K1. Off unless `--features torus-kernel`. The default build
    // does not compile the shader and does not need Metal for it.
    if std::env::var_os("CARGO_FEATURE_TORUS_KERNEL").is_some() {
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
            panic!(
                "om-engine-sys: feature torus-kernel needs Metal (packet T-K1); this target has none"
            );
        }
        compiled.push(rt.join("rt_torus_kernel.mm"));
        compile(
            native()
                .file(rt.join("rt_torus_kernel.mm"))
                .flag("-fobjc-arc"),
            "om_rt_torus_kernel",
        );
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=objc");
    }
    // This script states the per-file flags, so it is one of the files.
    compiled.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("build.rs"));
    write_engine_build(compiled, mlx.as_deref(), &native().get_compiler());
}
