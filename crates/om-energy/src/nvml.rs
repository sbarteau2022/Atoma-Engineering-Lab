//! A GPU's own energy count through NVML, the library `nvidia-smi` is built
//! on (`libnvidia-ml.so.1`, loaded when asked, never linked).
//!
//! Why not `nvidia-smi`: on a Kaggle T4 (driver 580, CUDA 13.0, read
//! 2026-12-28) `--query-gpu=total_energy_consumption` answers "is not a
//! valid field to query"; the count is NVML's
//! `nvmlDeviceGetTotalEnergyConsumption`, in mJ since the driver was loaded,
//! on Volta and newer.
//!
//! A call into the library can block for ever (a GPU that fell off the bus),
//! and nothing stops a thread inside it. So every query runs on a thread of
//! its own and is waited for at most [`WAIT`]. After one wait that ran out
//! the library is not called again in this process, and that thread stays.
//!
//! Provenance: written in this repository (2026-12-28, packet ENERGY-1).
//! The five entry points and their types are NVML's public API as declared
//! in `nvml.h` (NVIDIA's NVML API Reference, "Device Queries"). No source
//! file is carried.

use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::OnceLock;
use std::time::Duration;

/// The longest one query of the library is waited for.
pub const WAIT: Duration = Duration::from_secs(5);

type Ret = c_int;
const NVML_SUCCESS: Ret = 0;
type Init = unsafe extern "C" fn() -> Ret;
type Count = unsafe extern "C" fn(*mut c_uint) -> Ret;
type Handle = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> Ret;
type Name = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> Ret;
type Energy = unsafe extern "C" fn(*mut c_void, *mut c_ulonglong) -> Ret;
type ErrorString = unsafe extern "C" fn(Ret) -> *const c_char;

/// One GPU: its index, its name, and its count in µJ or why there is none.
pub type Gpu = (String, String, Result<u64, String>);

struct Lib {
    count: Count,
    handle: Handle,
    name: Name,
    energy: Energy,
    error: ErrorString,
}

// SAFETY of sharing: NVML is thread-safe once initialised (its reference,
// "Multi-threaded usage"); the table holds only function pointers.
static LIB: OnceLock<(String, Result<Lib, String>)> = OnceLock::new();

/// Set by the first query that ran out of [`WAIT`].
static STUCK: AtomicBool = AtomicBool::new(false);

fn stuck() -> String {
    format!(
        "NVML did not answer within {} s, and it is not called again in this process",
        WAIT.as_secs()
    )
}

#[allow(unsafe_code)]
fn symbol(lib: *mut c_void, name: &str) -> Result<*mut c_void, String> {
    let c = CString::new(name).map_err(|e| e.to_string())?;
    // SAFETY: `lib` is a handle dlopen returned and never closed; `c` is a
    // NUL-terminated name.
    let p = unsafe { libc::dlsym(lib, c.as_ptr()) };
    if p.is_null() {
        Err(format!("NVML has no {name}"))
    } else {
        Ok(p)
    }
}

#[allow(unsafe_code)]
fn open(path: &str) -> Result<Lib, String> {
    let c = CString::new(path).map_err(|e| e.to_string())?;
    // SAFETY: a NUL-terminated path; the handle is kept for the process.
    let lib = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if lib.is_null() {
        // SAFETY: dlerror returns a thread-local message or null.
        let why = unsafe {
            let e = libc::dlerror();
            if e.is_null() {
                "no message".to_string()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            }
        };
        return Err(format!("no NVML on this machine ({path}: {why})"));
    }
    // SAFETY: each pointer is the named NVML function, whose C type is the
    // one it is cast to (nvml.h).
    let lib = unsafe {
        let init: Init = std::mem::transmute::<*mut c_void, Init>(symbol(lib, "nvmlInit_v2")?);
        let l = Lib {
            count: std::mem::transmute::<*mut c_void, Count>(symbol(lib, "nvmlDeviceGetCount_v2")?),
            handle: std::mem::transmute::<*mut c_void, Handle>(symbol(
                lib,
                "nvmlDeviceGetHandleByIndex_v2",
            )?),
            name: std::mem::transmute::<*mut c_void, Name>(symbol(lib, "nvmlDeviceGetName")?),
            energy: std::mem::transmute::<*mut c_void, Energy>(symbol(
                lib,
                "nvmlDeviceGetTotalEnergyConsumption",
            )?),
            error: std::mem::transmute::<*mut c_void, ErrorString>(symbol(lib, "nvmlErrorString")?),
        };
        let r = init();
        if r != NVML_SUCCESS {
            return Err(format!("nvmlInit_v2 refused: {}", said(&l, r)));
        }
        l
    };
    Ok(lib)
}

#[allow(unsafe_code)]
fn said(l: &Lib, r: Ret) -> String {
    // SAFETY: nvmlErrorString returns a static string for any code.
    let p = unsafe { (l.error)(r) };
    if p.is_null() {
        format!("NVML error {r}")
    } else {
        // SAFETY: a static NUL-terminated string.
        format!(
            "{} (NVML {r})",
            unsafe { CStr::from_ptr(p) }.to_string_lossy()
        )
    }
}

/// Each GPU's index, name and count in µJ, or why none can be read, within
/// [`WAIT`].
pub fn query(path: &str) -> Result<Vec<Gpu>, String> {
    if STUCK.load(Ordering::SeqCst) {
        return Err(stuck());
    }
    let (tell, told) = mpsc::channel();
    let path = path.to_string();
    std::thread::Builder::new()
        .name("om-energy-nvml".into())
        .spawn(move || tell.send(ask(&path)))
        .map_err(|e| format!("the NVML thread cannot be started ({e})"))?;
    match told.recv_timeout(WAIT) {
        Ok(answer) => answer,
        Err(RecvTimeoutError::Timeout) => {
            STUCK.store(true, Ordering::SeqCst);
            Err(stuck())
        }
        Err(RecvTimeoutError::Disconnected) => Err("the NVML query panicked".into()),
    }
}

/// The query itself. One library is loaded per process, on the first call.
#[allow(unsafe_code)]
fn ask(path: &str) -> Result<Vec<Gpu>, String> {
    let (loaded, lib) = LIB.get_or_init(|| (path.to_string(), open(path)));
    if loaded != path {
        return Err(format!(
            "one NVML library is read per process, and {loaded} was loaded first"
        ));
    }
    let l = lib.as_ref().map_err(Clone::clone)?;
    let mut n: c_uint = 0;
    // SAFETY: NVML is initialised; `n` is a valid out pointer.
    let r = unsafe { (l.count)(&mut n) };
    if r != NVML_SUCCESS {
        return Err(format!("nvmlDeviceGetCount_v2 refused: {}", said(l, r)));
    }
    if n == 0 {
        return Err("NVML lists no GPU".into());
    }
    if n as usize > crate::MAX_SOURCES {
        return Err(format!(
            "NVML lists {n} GPUs, and a log names at most {} sources",
            crate::MAX_SOURCES
        ));
    }
    let mut out = Vec::new();
    for i in 0..n {
        let mut h: *mut c_void = std::ptr::null_mut();
        // SAFETY: `i` < the count NVML gave; `h` is a valid out pointer.
        let r = unsafe { (l.handle)(i, &mut h) };
        if r != NVML_SUCCESS {
            out.push((
                i.to_string(),
                "?".into(),
                Err(format!("no handle: {}", said(l, r))),
            ));
            continue;
        }
        let mut buf = [0u8; 96];
        // SAFETY: `h` is NVML's handle; the buffer is as long as it is said to be.
        let r = unsafe { (l.name)(h, buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_uint) };
        // No byte past the buffer is looked at, whatever was written in it.
        let name = match CStr::from_bytes_until_nul(&buf) {
            Ok(name) if r == NVML_SUCCESS => name.to_string_lossy().into_owned(),
            _ => "?".into(),
        };
        let mut mj: c_ulonglong = 0;
        // SAFETY: `h` is NVML's handle; `mj` is a valid out pointer.
        let r = unsafe { (l.energy)(h, &mut mj) };
        let value = if r == NVML_SUCCESS {
            mj.checked_mul(1000)
                .ok_or_else(|| format!("the count {mj} mJ is too large"))
        } else {
            Err(format!("the GPU gives no count: {}", said(l, r)))
        };
        out.push((i.to_string(), name, value));
    }
    Ok(out)
}
