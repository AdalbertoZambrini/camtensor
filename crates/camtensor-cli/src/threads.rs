//! CPU time of the process's threads, grouped by thread type (from the
//! thread names camtensor gives its threads). Windows and Linux; other
//! platforms report nothing.

use std::collections::BTreeMap;

/// CPU seconds (user + kernel) per thread id, with the thread name.
pub type ThreadTimes = BTreeMap<u64, (String, f64)>;

/// Id of the calling thread (as used in [`snapshot`]).
pub fn current_thread_id() -> u64 {
    imp::current_thread_id()
}

/// CPU time of every thread of this process.
pub fn snapshot() -> ThreadTimes {
    imp::snapshot()
}

/// Thread type of a thread name.
pub fn classify(name: &str, tid: u64, main_tid: u64) -> &'static str {
    if tid == main_tid {
        "consumer (bench thread)"
    } else if name.starts_with("ct-stream-") {
        "stream workers (gate, decode, preprocess)"
    } else if name.starts_with("ct-flush-") {
        "batch deadline (flush)"
    } else if name.starts_with("ct-io") {
        "I/O runtime (RTSP ingest)"
    } else if name.starts_with("ct-file-") {
        "file readers (demux)"
    } else if name.starts_with("ct-capture-") {
        "capture devices"
    } else {
        "other (driver, runtime)"
    }
}

/// CPU seconds per thread type between two snapshots (threads that exited
/// in between are not counted).
pub fn by_type(before: &ThreadTimes, after: &ThreadTimes, main_tid: u64) -> Vec<(String, f64)> {
    let mut m: BTreeMap<&'static str, f64> = BTreeMap::new();
    for (tid, (name, t)) in after {
        let t0 = before.get(tid).map_or(0.0, |(_, t0)| *t0);
        *m.entry(classify(name, *tid, main_tid)).or_default() += (t - t0).max(0.0);
    }
    let mut v: Vec<(String, f64)> = m.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v
}

#[cfg(windows)]
mod imp {
    use super::ThreadTimes;
    use std::ffi::c_void;

    type Handle = *mut c_void;
    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
    const TH32CS_SNAPTHREAD: u32 = 0x4;
    const THREAD_QUERY_LIMITED_INFORMATION: u32 = 0x0800;

    #[repr(C)]
    struct ThreadEntry32 {
        size: u32,
        usage: u32,
        thread_id: u32,
        owner_process_id: u32,
        base_pri: i32,
        delta_pri: i32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> Handle;
        fn Thread32First(snap: Handle, entry: *mut ThreadEntry32) -> i32;
        fn Thread32Next(snap: Handle, entry: *mut ThreadEntry32) -> i32;
        fn OpenThread(access: u32, inherit: i32, tid: u32) -> Handle;
        fn GetThreadTimes(
            h: Handle,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GetThreadDescription(h: Handle, desc: *mut *mut u16) -> i32;
        fn LocalFree(mem: *mut c_void) -> *mut c_void;
        fn CloseHandle(h: Handle) -> i32;
        fn GetCurrentProcessId() -> u32;
        fn GetCurrentThreadId() -> u32;
    }

    pub fn current_thread_id() -> u64 {
        // SAFETY: no arguments, always succeeds.
        unsafe { GetCurrentThreadId() as u64 }
    }

    pub fn snapshot() -> ThreadTimes {
        let mut out = ThreadTimes::new();
        // SAFETY: plain Win32 calls with valid arguments; every handle we
        // open is closed and the description buffer is freed.
        unsafe {
            let pid = GetCurrentProcessId();
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snap == INVALID_HANDLE_VALUE {
                return out;
            }
            let mut e = ThreadEntry32 {
                size: std::mem::size_of::<ThreadEntry32>() as u32,
                usage: 0,
                thread_id: 0,
                owner_process_id: 0,
                base_pri: 0,
                delta_pri: 0,
                flags: 0,
            };
            let mut ok = Thread32First(snap, &mut e);
            while ok != 0 {
                if e.owner_process_id == pid {
                    let h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, e.thread_id);
                    if !h.is_null() {
                        let (mut c, mut x, mut k, mut u) = Default::default();
                        if GetThreadTimes(h, &mut c, &mut x, &mut k, &mut u) != 0 {
                            let secs =
                                |f: FileTime| ((f.high as u64) << 32 | f.low as u64) as f64 / 1e7;
                            let mut name = String::new();
                            let mut p: *mut u16 = std::ptr::null_mut();
                            if GetThreadDescription(h, &mut p) >= 0 && !p.is_null() {
                                let mut n = 0;
                                while *p.add(n) != 0 {
                                    n += 1;
                                }
                                name = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
                                LocalFree(p.cast());
                            }
                            out.insert(e.thread_id as u64, (name, secs(k) + secs(u)));
                        }
                        CloseHandle(h);
                    }
                }
                ok = Thread32Next(snap, &mut e);
            }
            CloseHandle(snap);
        }
        out
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::ThreadTimes;

    /// `USER_HZ`, the unit of `/proc` CPU times (100 on every mainstream
    /// architecture).
    const TICKS: f64 = 100.0;

    pub fn current_thread_id() -> u64 {
        std::fs::read_link("/proc/thread-self")
            .ok()
            .and_then(|p| p.file_name().and_then(|n| n.to_str()).and_then(|n| n.parse().ok()))
            .unwrap_or(0)
    }

    pub fn snapshot() -> ThreadTimes {
        let mut out = ThreadTimes::new();
        let Ok(dir) = std::fs::read_dir("/proc/self/task") else { return out };
        for e in dir.flatten() {
            let Some(tid) = e.file_name().to_str().and_then(|n| n.parse::<u64>().ok()) else {
                continue;
            };
            let name = std::fs::read_to_string(e.path().join("comm")).unwrap_or_default();
            let Ok(stat) = std::fs::read_to_string(e.path().join("stat")) else { continue };
            // Fields after the parenthesised command: state is field 3,
            // utime 14, stime 15.
            let Some(rest) = stat.rsplit_once(')').map(|x| x.1) else { continue };
            let f: Vec<&str> = rest.split_whitespace().collect();
            let t = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
            out.insert(tid, (name.trim().to_string(), (t(11) + t(12)) / TICKS));
        }
        out
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod imp {
    use super::ThreadTimes;

    pub fn current_thread_id() -> u64 {
        0
    }

    pub fn snapshot() -> ThreadTimes {
        ThreadTimes::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sees_named_threads() {
        let me = current_thread_id();
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let h = std::thread::Builder::new()
            .name("ct-stream-test".into())
            .spawn(move || {
                let t = std::time::Instant::now();
                let mut x = 0u64;
                while t.elapsed() < std::time::Duration::from_millis(50) {
                    x = x.wrapping_add(1);
                }
                std::hint::black_box(x);
                let _ = rx.recv();
            })
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(80));
        let s = snapshot();
        tx.send(()).unwrap();
        h.join().unwrap();
        if cfg!(any(windows, target_os = "linux")) {
            assert!(s.contains_key(&me));
            let (_, cpu) = s.values().find(|(n, _)| n == "ct-stream-test").expect("named thread");
            assert!(*cpu > 0.0);
            let v = by_type(&ThreadTimes::new(), &s, me);
            assert!(v.iter().any(|(k, _)| k.starts_with("stream workers")));
        }
    }
}
