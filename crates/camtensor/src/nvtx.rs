//! NVTX ranges (`decode`, `preprocess`, `batch`) for Nsight Systems,
//! loaded at runtime.
//!
//! Nothing is linked at build time. [`init`] (called when an engine starts)
//! looks for a tool, in this order:
//!
//! 1. `NVTX_INJECTION64_PATH` (set by `nsys profile`): the injection library
//!    is loaded and initialised through the NVTX v3 export-table protocol
//!    (`InitializeInjectionNvtx2`), exactly like the NVTX v3 headers do; the
//!    tool then fills the core function slots.
//! 2. `CAMTENSOR_NVTX=1`: the NVTX v2 shim (`nvToolsExt64_1.dll` /
//!    `libnvToolsExt.so.1`, also searched in `%NVTOOLSEXT_PATH%\bin\x64`).
//!
//! `CAMTENSOR_NVTX=0` disables both. Without a tool, every range is a
//! single relaxed atomic load and a predictable branch.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

/// `NvtxCallbackIdCore` values used here.
const CBID_RANGE_START_A: usize = 5;
const CBID_RANGE_END: usize = 7;
const CBID_RANGE_PUSH_A: usize = 9;
const CBID_RANGE_POP: usize = 11;
/// `NVTX_CBID_CORE_SIZE`.
const CORE_SIZE: usize = 16;
/// Slots handed out for the other modules (CUDA, OpenCL, CUDART, CORE2,
/// SYNC): never called, sized generously so that a tool can fill them.
const OTHER_SIZE: usize = 64;
const N_MODULES: usize = 7;

const ETID_CALLBACKS: u32 = 1;
const ETID_VERSIONINFO: u32 = 3;
const NVTX_VERSION: u32 = 3;

type Slot = AtomicPtr<c_void>;

static ENABLED: AtomicBool = AtomicBool::new(false);
static CORE: [Slot; CORE_SIZE] = [const { AtomicPtr::new(std::ptr::null_mut()) }; CORE_SIZE];
static OTHER: [[Slot; OTHER_SIZE]; N_MODULES] =
    [const { [const { AtomicPtr::new(std::ptr::null_mut()) }; OTHER_SIZE] }; N_MODULES];

/// Tables of slot pointers (`NvtxFunctionTable`): entry 0 and the entry
/// after the last are null, as in the NVTX headers.
struct Tables {
    core: [*mut *mut c_void; CORE_SIZE + 1],
    other: [[*mut *mut c_void; OTHER_SIZE + 1]; N_MODULES],
}
// SAFETY: the tables only hold addresses of 'static atomics; they are
// written once before being shared.
unsafe impl Send for Tables {}
// SAFETY: see above; never mutated after construction.
unsafe impl Sync for Tables {}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut core = [std::ptr::null_mut(); CORE_SIZE + 1];
        for (i, e) in core.iter_mut().enumerate().take(CORE_SIZE).skip(1) {
            *e = CORE[i].as_ptr();
        }
        let mut other = [[std::ptr::null_mut(); OTHER_SIZE + 1]; N_MODULES];
        for (m, t) in other.iter_mut().enumerate() {
            for (i, e) in t.iter_mut().enumerate().take(OTHER_SIZE).skip(1) {
                *e = OTHER[m][i].as_ptr();
            }
        }
        Tables { core, other }
    })
}

#[repr(C)]
struct ExportTableCallbacks {
    struct_size: usize,
    get_module_function_table:
        unsafe extern "system" fn(c_int, *mut *mut *mut *mut c_void, *mut u32) -> c_int,
}

#[repr(C)]
struct ExportTableVersionInfo {
    struct_size: usize,
    version: u32,
    reserved0: u32,
    set_injection_nvtx_version: unsafe extern "system" fn(u32),
}

static CALLBACKS: ExportTableCallbacks = ExportTableCallbacks {
    struct_size: std::mem::size_of::<ExportTableCallbacks>(),
    get_module_function_table,
};

static VERSION_INFO: ExportTableVersionInfo = ExportTableVersionInfo {
    struct_size: std::mem::size_of::<ExportTableVersionInfo>(),
    version: NVTX_VERSION,
    reserved0: 0,
    set_injection_nvtx_version,
};

/// `NvtxExportTableCallbacks::GetModuleFunctionTable`.
unsafe extern "system" fn get_module_function_table(
    module: c_int,
    out_table: *mut *mut *mut *mut c_void,
    out_size: *mut u32,
) -> c_int {
    let t = tables();
    let (table, size) = match module {
        1 => (t.core.as_ptr() as *mut *mut *mut c_void, CORE_SIZE as u32),
        2..=6 => (t.other[module as usize].as_ptr() as *mut *mut *mut c_void, OTHER_SIZE as u32),
        _ => return 0,
    };
    if !out_size.is_null() {
        // SAFETY: the tool passes a valid out pointer (or null).
        unsafe { *out_size = size };
    }
    if !out_table.is_null() {
        // SAFETY: as above.
        unsafe { *out_table = table };
    }
    1
}

unsafe extern "system" fn set_injection_nvtx_version(_version: u32) {}

/// `NvtxGetExportTableFunc_t` handed to the injection library.
unsafe extern "system" fn get_export_table(id: u32) -> *const c_void {
    match id {
        ETID_CALLBACKS => &CALLBACKS as *const ExportTableCallbacks as *const c_void,
        ETID_VERSIONINFO => &VERSION_INFO as *const ExportTableVersionInfo as *const c_void,
        _ => std::ptr::null(),
    }
}

/// Loads an NVTX tool if one is present (idempotent). Returns `true` when
/// ranges are recorded.
pub(crate) fn init() -> bool {
    static INIT: OnceLock<bool> = OnceLock::new();
    *INIT.get_or_init(|| {
        let on = match load() {
            Ok(Some(what)) => {
                tracing::info!("NVTX ranges enabled ({what})");
                true
            }
            Ok(None) => false,
            Err(e) => {
                tracing::warn!("NVTX: {e}");
                false
            }
        };
        let on = on
            && !CORE[CBID_RANGE_PUSH_A].load(Ordering::Acquire).is_null()
            && !CORE[CBID_RANGE_POP].load(Ordering::Acquire).is_null();
        ENABLED.store(on, Ordering::Release);
        on
    })
}

/// `true` when a tool records the ranges.
pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

fn load() -> Result<Option<String>, String> {
    if std::env::var("CAMTENSOR_NVTX").as_deref() == Ok("0") {
        return Ok(None);
    }
    let var = if cfg!(target_pointer_width = "64") {
        "NVTX_INJECTION64_PATH"
    } else {
        "NVTX_INJECTION32_PATH"
    };
    if let Some(path) = std::env::var_os(var).filter(|p| !p.is_empty() && p != "./.") {
        // SAFETY: loading the tool library the profiler asked for runs its
        // initialisers; that is the documented NVTX injection mechanism.
        let lib = unsafe { libloading::Library::new(&path) }
            .map_err(|e| format!("cannot load {}: {e}", path.to_string_lossy()))?;
        type InitFn =
            unsafe extern "system" fn(unsafe extern "system" fn(u32) -> *const c_void) -> c_int;
        // SAFETY: symbol type from the NVTX v3 headers
        // (`NvtxInitializeInjectionNvtxFunc_t`).
        let init: libloading::Symbol<InitFn> = unsafe { lib.get(b"InitializeInjectionNvtx2\0") }
            .map_err(|e| format!("{}: {e}", path.to_string_lossy()))?;
        // SAFETY: we pass our export-table getter; the tool fills the slots.
        let ok = unsafe { init(get_export_table) };
        if ok == 0 {
            return Err("injection library initialisation returned 0".into());
        }
        // The tool stays loaded for the life of the process.
        std::mem::forget(lib);
        return Ok(Some(path.to_string_lossy().into_owned()));
    }
    if std::env::var("CAMTENSOR_NVTX").as_deref() == Ok("1") {
        return load_v2().map(Some);
    }
    Ok(None)
}

fn load_v2() -> Result<String, String> {
    let names: &[&str] = if cfg!(windows) {
        &["nvToolsExt64_1.dll"]
    } else if cfg!(target_os = "macos") {
        &["libnvToolsExt.dylib"]
    } else {
        &["libnvToolsExt.so.1", "libnvToolsExt.so"]
    };
    let mut candidates: Vec<std::path::PathBuf> = names.iter().map(Into::into).collect();
    if let Some(dir) = std::env::var_os("NVTOOLSEXT_PATH") {
        let dir = std::path::PathBuf::from(dir);
        for n in names {
            candidates.push(dir.join("bin").join("x64").join(n));
            candidates.push(dir.join("lib64").join(n));
        }
    }
    for c in &candidates {
        // SAFETY: loading the NVTX shim library; it has no side effects
        // beyond its own initialisation.
        let Ok(lib) = (unsafe { libloading::Library::new(c) }) else { continue };
        let sym = |name: &[u8]| -> Option<*mut c_void> {
            // SAFETY: we only read the address of an exported function.
            unsafe { lib.get::<*mut c_void>(name) }.ok().map(|s| *s)
        };
        let (Some(push), Some(pop), Some(start), Some(end)) = (
            sym(b"nvtxRangePushA\0"),
            sym(b"nvtxRangePop\0"),
            sym(b"nvtxRangeStartA\0"),
            sym(b"nvtxRangeEnd\0"),
        ) else {
            continue;
        };
        CORE[CBID_RANGE_PUSH_A].store(push, Ordering::Release);
        CORE[CBID_RANGE_POP].store(pop, Ordering::Release);
        CORE[CBID_RANGE_START_A].store(start, Ordering::Release);
        CORE[CBID_RANGE_END].store(end, Ordering::Release);
        std::mem::forget(lib);
        return Ok(c.to_string_lossy().into_owned());
    }
    Err(format!("CAMTENSOR_NVTX=1 but none of {names:?} could be loaded"))
}

/// A thread-local range (`nvtxRangePushA` / `nvtxRangePop`), closed on drop.
#[must_use]
pub(crate) struct Range(bool);

/// Opens a thread-local range named `name`.
#[inline]
pub(crate) fn range(name: &'static CStr) -> Range {
    if !enabled() {
        return Range(false);
    }
    let f = CORE[CBID_RANGE_PUSH_A].load(Ordering::Relaxed);
    if f.is_null() {
        return Range(false);
    }
    // SAFETY: the slot holds `nvtxRangePushA` (`int (const char*)`) set by
    // the tool or the shim; `name` is a NUL-terminated static string.
    unsafe {
        let f: unsafe extern "system" fn(*const c_char) -> c_int = std::mem::transmute(f);
        f(name.as_ptr());
    }
    Range(true)
}

impl Drop for Range {
    #[inline]
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        let f = CORE[CBID_RANGE_POP].load(Ordering::Relaxed);
        if f.is_null() {
            return;
        }
        // SAFETY: the slot holds `nvtxRangePop` (`int (void)`).
        unsafe {
            let f: unsafe extern "system" fn() -> c_int = std::mem::transmute(f);
            f();
        }
    }
}

/// Starts a process-wide range that may end on another thread
/// (`nvtxRangeStartA`); returns its id (0 when disabled).
#[inline]
pub(crate) fn start(name: &'static CStr) -> u64 {
    if !enabled() {
        return 0;
    }
    let f = CORE[CBID_RANGE_START_A].load(Ordering::Relaxed);
    if f.is_null() {
        return 0;
    }
    // SAFETY: the slot holds `nvtxRangeStartA` (`nvtxRangeId_t (const char*)`).
    unsafe {
        let f: unsafe extern "system" fn(*const c_char) -> u64 = std::mem::transmute(f);
        f(name.as_ptr())
    }
}

/// Ends a range started with [`start`].
#[inline]
pub(crate) fn end(id: u64) {
    if id == 0 || !enabled() {
        return;
    }
    let f = CORE[CBID_RANGE_END].load(Ordering::Relaxed);
    if f.is_null() {
        return;
    }
    // SAFETY: the slot holds `nvtxRangeEnd` (`void (nvtxRangeId_t)`).
    unsafe {
        let f: unsafe extern "system" fn(u64) = std::mem::transmute(f);
        f(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());

    unsafe extern "system" fn push(s: *const c_char) -> c_int {
        // SAFETY: called with our NUL-terminated names.
        let s = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
        LOG.lock().unwrap().push(format!("push {s}"));
        0
    }
    unsafe extern "system" fn pop() -> c_int {
        LOG.lock().unwrap().push("pop".into());
        0
    }
    unsafe extern "system" fn start_a(_s: *const c_char) -> u64 {
        42
    }
    unsafe extern "system" fn end_r(id: u64) {
        LOG.lock().unwrap().push(format!("end {id}"));
    }

    /// Plays the part of an injection library (what `nsys` does in
    /// `InitializeInjectionNvtx2`): fetch the export table, ask for the
    /// core module's function table and fill the slots.
    unsafe extern "system" fn fake_injection(
        get: unsafe extern "system" fn(u32) -> *const c_void,
    ) -> c_int {
        // SAFETY: test code following the NVTX v3 protocol.
        unsafe {
            let ver = &*(get(ETID_VERSIONINFO) as *const ExportTableVersionInfo);
            assert_eq!(ver.version, 3);
            assert_eq!(ver.struct_size, 24);
            let cb = &*(get(ETID_CALLBACKS) as *const ExportTableCallbacks);
            assert_eq!(cb.struct_size, 16);
            let mut table: *mut *mut *mut c_void = std::ptr::null_mut();
            let mut size = 0u32;
            assert_eq!((cb.get_module_function_table)(1, &mut table, &mut size), 1);
            assert_eq!(size, 16);
            assert!((*table).is_null());
            assert!((*table.add(16)).is_null());
            *(*table.add(CBID_RANGE_PUSH_A)) = push as *mut c_void;
            *(*table.add(CBID_RANGE_POP)) = pop as *mut c_void;
            *(*table.add(CBID_RANGE_START_A)) = start_a as *mut c_void;
            *(*table.add(CBID_RANGE_END)) = end_r as *mut c_void;
            // Other modules get tables too; unknown ones are refused.
            assert_eq!((cb.get_module_function_table)(5, &mut table, &mut size), 1);
            assert_eq!((cb.get_module_function_table)(0, &mut table, &mut size), 0);
            assert_eq!((cb.get_module_function_table)(99, &mut table, &mut size), 0);
            assert!(get(2).is_null());
        }
        1
    }

    #[test]
    fn export_table_protocol() {
        assert!(!enabled());
        {
            let _r = range(c"noop");
        }
        assert_eq!(start(c"noop"), 0);
        // SAFETY: the fake injection only touches our tables.
        assert_eq!(unsafe { fake_injection(get_export_table) }, 1);
        ENABLED.store(true, Ordering::Release);
        {
            let _r = range(c"camtensor/decode");
        }
        let id = start(c"camtensor/batch");
        end(id);
        ENABLED.store(false, Ordering::Release);
        for s in [CBID_RANGE_PUSH_A, CBID_RANGE_POP, CBID_RANGE_START_A, CBID_RANGE_END] {
            CORE[s].store(std::ptr::null_mut(), Ordering::Release);
        }
        // Other tests may run ranges concurrently: look for ours only.
        let log = LOG.lock().unwrap();
        let i = log.iter().position(|l| l == "push camtensor/decode").expect("push");
        assert!(log[i..].iter().any(|l| l == "pop"));
        assert!(log.iter().any(|l| l == "end 42"));
    }
}
