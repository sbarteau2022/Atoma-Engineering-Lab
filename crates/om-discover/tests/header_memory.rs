//! What reading a weight file's header holds in memory. A binary of its own:
//! the peak is the process's (DIS-4 of
//! `evidence/crate-audit/om-discover/PREREG-FIX.txt`).
//!
//! Provenance: written in this repository (2026-12-25, crate audit 5).
#![cfg(target_os = "linux")]

use om_discover::safetensors::read_header;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

/// The most memory this process has held, in bytes.
fn peak() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
    let kib = line.split_whitespace().nth(1).unwrap();
    kib.parse::<u64>().unwrap() * 1024
}

/// A 40 MB header, of tensors with names of a real length, and of one shape
/// or one metadata value that takes it all. 770 MB before the fix.
#[test]
fn a_40_megabyte_header_is_read_in_under_200_megabytes() {
    const SIZE: usize = 40_000_000;
    let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("om-discover-header-{}", std::process::id()));
    let mut tensors = String::from("{");
    let mut count = 0u64;
    while tensors.len() < SIZE {
        let comma = if count == 0 { "" } else { "," };
        write!(
            tensors,
            r#"{comma}"language_model.model.layers.{count}.mlp.switch_mlp.up_proj.weight":{{"dtype":"U8","shape":[1,1],"data_offsets":[{count},{}]}}"#,
            count + 1
        )
        .unwrap();
        count += 1;
    }
    tensors.push('}');
    let shape = format!(
        r#"{{"w":{{"dtype":"U8","shape":[1{}],"data_offsets":[0,1]}}}}"#,
        ",1".repeat(SIZE / 2)
    );
    let metadata = format!(r#"{{"__metadata__":[[]{}]}}"#, ",[]".repeat(SIZE / 3));
    let write = |text: String, data: u64| {
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
        file.write_all(text.as_bytes()).unwrap();
        file.set_len(8 + text.len() as u64 + data).unwrap();
    };
    for (text, data, reads) in [
        (tensors, count, true),
        (shape, 1, false),
        (metadata, 0, false),
    ] {
        write(text, data);
        // The peak starts again from what the process holds now.
        std::fs::write("/proc/self/clear_refs", "5").unwrap();
        let held = peak();
        let read = read_header(&path);
        let took = peak() - held;
        println!(
            "tensors={:?} bytes={took}",
            read.as_ref().map(|h| h.tensors.len())
        );
        assert_eq!(read.is_ok(), reads);
        assert!(took < 200_000_000, "{took} bytes");
    }
    std::fs::remove_file(&path).unwrap();
}
