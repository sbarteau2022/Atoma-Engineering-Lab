//! No name declared in the kernel headers is a Metal type name.
//!
//! The exact and fixed-point kernels are written once and compiled twice: as
//! C++ for the CPU twin and, through a prelude, as Metal. A local called
//! `half` is a C++ identifier and a Metal type, so the twin compiles and
//! passes in the cloud while the Metal build fails on the M1 ("cannot combine
//! with previous 'type-name' declaration specifier"). That happened twice in
//! `rt_exact_qmv.h` (`rtex_u64 half`, the M1 nights of 2026-12-21 and
//! 2026-12-22). No cloud build compiles Metal, so this test reads every
//! `native/rt/*.h` as text and refuses a declaration whose declared name is a
//! Metal scalar or vector type, an address space or a Metal keyword. It is a
//! text check: it proves no Metal compiles, only that this class of break
//! cannot come back unnoticed.
//!
//! Provenance: written in this repository (2026-12-22, engine thread).

use std::fs;
use std::path::Path;

/// Metal Shading Language 3 names a C++ twin may use but Metal may not
/// redeclare: scalar and vector types, address spaces, function qualifiers.
const METAL_NAMES: &[&str] = &[
    "half",
    "bfloat",
    "uchar",
    "ushort",
    "uint",
    "ulong",
    "half2",
    "half3",
    "half4",
    "float2",
    "float3",
    "float4",
    "int2",
    "int3",
    "int4",
    "uint2",
    "uint3",
    "uint4",
    "device",
    "constant",
    "thread",
    "threadgroup",
    "kernel",
    "vertex",
    "fragment",
    "texture",
    "sampler",
];

/// Declarations `<type> <name>` followed by `=`, `;`, `,`, `[` or `)`, where
/// `<type>` is an identifier (rt*_ typedefs included) or a builtin.
fn offending(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let code = line.split("//").next().unwrap_or("");
        let toks: Vec<&str> = code
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || "=;,[)".contains(c)))
            .filter(|t| !t.is_empty())
            .collect();
        for w in toks.windows(2) {
            let ty = w[0];
            let rest = w[1];
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            let after = &rest[name.len()..];
            let is_type =
                ty.starts_with("rt") || ["float", "int", "unsigned", "long", "bool"].contains(&ty);
            if is_type
                && METAL_NAMES.contains(&name.as_str())
                && after.starts_with(['=', ';', ',', '[', ')'])
            {
                out.push((n + 1, line.trim().to_string()));
            }
        }
        // `type name =` with spaces lands as two tokens and a bare `=` token.
        let words: Vec<&str> = code.split_whitespace().collect();
        for w in words.windows(3) {
            let is_type = w[0].starts_with("rt")
                || ["float", "int", "unsigned", "long", "bool"].contains(&w[0]);
            if is_type && METAL_NAMES.contains(&w[1]) && ["=", ";", ","].contains(&w[2]) {
                out.push((n + 1, line.trim().to_string()));
            }
        }
    }
    out.dedup();
    out
}

#[test]
fn no_kernel_header_declares_a_metal_type_name() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/rt");
    let mut bad = Vec::new();
    let mut read = 0;
    for e in fs::read_dir(&dir).expect("native/rt") {
        let p = e.unwrap().path();
        if p.extension().and_then(|x| x.to_str()) != Some("h") {
            continue;
        }
        read += 1;
        let text = fs::read_to_string(&p).unwrap();
        for (n, l) in offending(&text) {
            bad.push(format!(
                "{}:{n}: {l}",
                p.file_name().unwrap().to_string_lossy()
            ));
        }
    }
    assert!(read > 20, "read only {read} headers from {}", dir.display());
    assert!(
        bad.is_empty(),
        "a Metal type name is declared as a variable (breaks the Metal build):\n{}",
        bad.join("\n")
    );
}

#[test]
fn the_check_refuses_planted_names() {
    assert_eq!(
        offending("        rtex_u64 half = ((rtex_u64)1) << 3; \\").len(),
        1
    );
    assert_eq!(offending("    float uint;").len(), 1);
    assert_eq!(offending("RTPM_FN float f(rtex_i64 device) {").len(), 1);
    assert_eq!(
        offending("        rtex_u64 halfway = 1; // half of it").len(),
        0
    );
    assert_eq!(offending("    thread float x_thread[4];").len(), 0);
    assert_eq!(
        offending("    const device float* x [[buffer(0)]],").len(),
        0
    );
}

/// MLX's `metal_kernel` passes an input with fewer than 8 elements in the
/// `constant` address space, not `device` (mlx `custom_kernel.cpp`,
/// `max_constant_array_size = 8`). A body that casts an input to a `device`
/// pointer then fails to compile, but only on a model whose layer makes that
/// input small: the exact kernel cast `scales` and `biases` this way and
/// compiled on Qwen's shapes, then failed on the step-program test's tiny
/// model on the M1 (2026-12-22, "C-style cast from 'const constant ..."). A
/// cast `(const device T*)name` or `(device T*)name` is refused unless the
/// line says why the array is never under 8 elements. Files whose kernels
/// read only weights are listed, not annotated, because their bodies are
/// pinned by digest (the R-042 rows probe and G1).
fn device_casts(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let code = line.split("//").next().unwrap_or("");
        let cast = code.contains("(const device ")
            || code.contains("((const device ")
            || code.contains("(device ");
        let is_cast = cast
            && code.split("device ").skip(1).any(|r| {
                r.split_once(')').is_some_and(|(ty, rest)| {
                    ty.trim_end().ends_with('*')
                        && rest.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                })
            });
        if is_cast && !line.contains("never under 8 elements") {
            out.push((n + 1, line.trim().to_string()));
        }
    }
    out
}

/// Weight-only kernels: `w` is a whole matrix.
const WEIGHT_ONLY: &[&str] = &["rt_qmv_rows.h", "rt_qmv_rows_few.h", "rt_qmv_rows_ru.h"];

#[test]
fn no_kernel_body_casts_an_input_to_a_device_pointer() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/rt");
    let mut bad = Vec::new();
    for e in fs::read_dir(&dir).expect("native/rt") {
        let p = e.unwrap().path();
        let file = p.file_name().unwrap().to_string_lossy().to_string();
        if p.extension().and_then(|x| x.to_str()) != Some("h")
            || WEIGHT_ONLY.contains(&file.as_str())
        {
            continue;
        }
        for (n, l) in device_casts(&fs::read_to_string(&p).unwrap()) {
            bad.push(format!("{file}:{n}: {l}"));
        }
    }
    assert!(
        bad.is_empty(),
        "a kernel body casts to a device pointer; an input under 8 elements is `constant` and the Metal build fails:\n{}",
        bad.join("\n")
    );
}

#[test]
fn the_cast_check_refuses_planted_casts() {
    assert_eq!(
        device_casts("    sc = ((const device rtpm_u16*)scales)[row];").len(),
        1
    );
    assert_eq!(
        device_casts("  const device rtfx_u16* xv = (const device rtfx_u16*)x + v; \\").len(),
        1
    );
    assert_eq!(device_casts("    sc = scales[row];").len(), 0);
    assert_eq!(
        device_casts("  const device float* x [[buffer(0)]],").len(),
        0
    );
    assert_eq!(
        device_casts("  const device rtex_i32* xg = (const device rtex_i32*)xp + 1; /* never under 8 elements */").len(),
        0
    );
}
