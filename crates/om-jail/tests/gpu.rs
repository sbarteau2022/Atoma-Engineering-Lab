//! The GPU option on a machine with an NVIDIA GPU: a command starts CUDA
//! inside the jail when the option is given and not when it is not, and the
//! rest of the jail stands under it. The library that starts CUDA is the
//! driver's own, called from Python, so no CUDA tool has to be installed.
//!
//! The gate's machines have no GPU: there the refusal is what is tested, and
//! the rest says `NOT CHECKED (machine)`. Where and when it ran on one is in
//! evidence/review/jail-machines.txt.
//!
//! Provenance: written in this repository (2026-12-25). No source file is
//! carried. The calls are the CUDA driver interface's (cuInit,
//! cuDeviceGetCount, cuCtxCreate_v2, cuMemAlloc_v2, cuMemsetD8_v2,
//! cuMemcpyDtoH_v2).

#![cfg(target_os = "linux")]

use om_jail::{
    Jail, Network, DEVICES_CLOSED, DEVICES_CLOSED_BUT_GPU, NETWORK_CLOSED_BUT_GPU,
    OTHER_SOCKETS_CLOSED_BUT_GPU,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Starts CUDA on the first device, writes a megabyte there and reads it
/// back.
const CUDA: &str = r#"
import ctypes, sys
cuda = ctypes.CDLL("libcuda.so.1")
def call(name, *args):
    got = getattr(cuda, name)(*args)
    if got != 0:
        print(name, got)
        sys.exit(1)
call("cuInit", 0)
count, device, context = ctypes.c_int(), ctypes.c_int(), ctypes.c_void_p()
call("cuDeviceGetCount", ctypes.byref(count))
call("cuDeviceGet", ctypes.byref(device), 0)
call("cuCtxCreate_v2", ctypes.byref(context), 0, device)
at, size = ctypes.c_uint64(), 1 << 20
call("cuMemAlloc_v2", ctypes.byref(at), ctypes.c_size_t(size))
call("cuMemsetD8_v2", at, ctypes.c_ubyte(7), ctypes.c_size_t(size))
back = (ctypes.c_ubyte * size)()
call("cuMemcpyDtoH_v2", back, at, ctypes.c_size_t(size))
print("cuda", count.value, set(back))
"#;

fn run(jail: Option<&Jail>, work: &Path, script: &str) -> (i32, String, String) {
    let ruleset = jail.map(|jail| jail.ruleset(work).unwrap());
    let mut cmd = match &ruleset {
        Some(ruleset) => ruleset.command("/bin/bash"),
        None => Command::new("/bin/bash"),
    };
    // The driver's libraries are where the machine's own environment says.
    let libraries = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
    let out = cmd
        .args(["-c", script])
        .current_dir(work)
        .env_clear()
        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .env("LD_LIBRARY_PATH", libraries)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).trim().to_string();
    (
        out.status.code().unwrap_or(-1),
        text(&out.stdout),
        text(&out.stderr),
    )
}

/// Where the driver's libraries are, if not under the system directories:
/// read grants, as an operator would give them.
fn libraries() -> Vec<PathBuf> {
    std::env::var("LD_LIBRARY_PATH")
        .unwrap_or_default()
        .split(':')
        .map(PathBuf::from)
        .filter(|p| p.is_absolute() && p.is_dir())
        .collect()
}

#[test]
fn a_command_starts_cuda_only_when_the_gpu_was_asked_for() {
    let plain = |network| Jail::new(libraries(), vec![], network).unwrap();
    assert!(plain(Network::Closed).closes().contains(&DEVICES_CLOSED));
    let asked = plain(Network::Closed).with_gpu();
    if !Path::new("/dev/nvidiactl").exists() {
        let why = asked.unwrap_err();
        assert!(why.contains("/dev/nvidiactl is not there"), "{why}");
        eprintln!("NOT CHECKED (machine): this machine has no NVIDIA GPU, so CUDA was not started");
        return;
    }
    let work = std::env::temp_dir().join(format!("om-jail-gpu-{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).unwrap();
    fs::write(work.join("cuda.py"), CUDA).unwrap();
    let start = "python3 cuda.py";
    let (code, expected, err) = run(None, &work, start);
    if code != 0 {
        eprintln!("NOT CHECKED (tool): CUDA does not start here without a jail: {expected} {err}");
        return;
    }
    println!("control: {expected}");
    for network in [Network::Internet, Network::Closed] {
        let (code, out, err) = run(Some(&plain(network)), &work, start);
        println!("{network:?} without the option: {code} {out} {err}");
        assert_ne!(code, 0, "{network:?}: CUDA started without the option");
        let jail = match plain(network).with_gpu() {
            Err(why) if why.contains("is not mounted read-only") => {
                eprintln!("NOT CHECKED (machine): root is refused the GPU here: {why}");
                return;
            }
            jail => jail.unwrap(),
        };
        println!("{network:?} grants {:?}", jail.gpu());
        assert_eq!(jail.closes()[0], DEVICES_CLOSED_BUT_GPU);
        let sockets = match network {
            Network::Internet => OTHER_SOCKETS_CLOSED_BUT_GPU,
            Network::Closed => NETWORK_CLOSED_BUT_GPU,
        };
        assert_eq!(jail.closes().last(), Some(&sockets));
        let (code, out, err) = run(Some(&jail), &work, start);
        println!("{network:?} with the option: {code} {out} {err}");
        assert_eq!((code, &out), (0, &expected), "{network:?}: {err}");
        // The machine's settings stay shut (opened, never written).
        let setting = "/proc/sys/kernel/core_pattern";
        let (code, _, err) = run(Some(&jail), &work, &format!("exec 3<> {setting}"));
        assert_ne!(code, 0, "{setting}: {err}");
        // Nothing else of the driver's, and no other device.
        for device in ["/dev/nvidia-uvm-tools", "/dev/nvidia-modeset", "/dev/tty"] {
            if Path::new(device).exists() {
                let (code, _, _) = run(Some(&jail), &work, &format!("exec 3< {device}"));
                assert_ne!(code, 0, "{device}");
            }
        }
    }
    fs::remove_dir_all(&work).unwrap();
}
