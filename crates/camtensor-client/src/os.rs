//! Operating-system helpers for transferring CUDA memory handles between the
//! service and its clients (used by both sides).
//!
//! * Windows: the service duplicates its NT handles into the client process
//!   (`OpenProcess(PROCESS_DUP_HANDLE)` + `DuplicateHandle`) after checking
//!   that the client process owns the loopback TCP connection
//!   (`GetExtendedTcpTable`).
//! * Linux: file descriptors travel as `SCM_RIGHTS` ancillary data over the
//!   Unix-socket data plane, or are fetched by the client with
//!   `pidfd_getfd` over loopback TCP (needs ptrace permission on the
//!   service, e.g. same user and `kernel.yama.ptrace_scope` 0).

#[cfg(windows)]
pub use windows::*;

#[cfg(unix)]
pub use unix::*;

#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::io;
    use std::net::SocketAddr;
    use std::os::windows::io::{AsRawHandle, BorrowedHandle, FromRawHandle, OwnedHandle};

    type Handle = *mut c_void;

    const PROCESS_DUP_HANDLE: u32 = 0x0040;
    const DUPLICATE_CLOSE_SOURCE: u32 = 0x1;
    const DUPLICATE_SAME_ACCESS: u32 = 0x2;
    const AF_INET: u32 = 2;
    const AF_INET6: u32 = 23;
    const TCP_TABLE_OWNER_PID_CONNECTIONS: u32 = 4;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    const NO_ERROR: u32 = 0;

    #[link(name = "kernel32", kind = "raw-dylib")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
        fn DuplicateHandle(
            src_process: Handle,
            src: Handle,
            dst_process: Handle,
            dst: *mut Handle,
            access: u32,
            inherit: i32,
            options: u32,
        ) -> i32;
        fn GetCurrentProcess() -> Handle;
    }

    #[link(name = "iphlpapi", kind = "raw-dylib")]
    unsafe extern "system" {
        fn GetExtendedTcpTable(
            table: *mut c_void,
            size: *mut u32,
            order: i32,
            af: u32,
            class: u32,
            reserved: u32,
        ) -> u32;
    }

    /// An open process handle with `PROCESS_DUP_HANDLE` access.
    #[derive(Debug)]
    pub struct TargetProcess {
        handle: OwnedHandle,
        pid: u32,
    }

    impl TargetProcess {
        /// Opens process `pid` to duplicate handles into it.
        pub fn open(pid: u32) -> io::Result<Self> {
            // SAFETY: plain Win32 call; the result is checked.
            let h = unsafe { OpenProcess(PROCESS_DUP_HANDLE, 0, pid) };
            if h.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: OpenProcess returned a new handle that we own.
            Ok(Self { handle: unsafe { OwnedHandle::from_raw_handle(h) }, pid })
        }

        /// Process id.
        pub fn pid(&self) -> u32 {
            self.pid
        }

        /// Duplicates `h` into the process; returns the handle value valid
        /// in that process (not inheritable, same access).
        pub fn duplicate(&self, h: BorrowedHandle<'_>) -> io::Result<u64> {
            let mut out: Handle = std::ptr::null_mut();
            // SAFETY: all handles are valid; `out` is a valid out pointer.
            let ok = unsafe {
                DuplicateHandle(
                    GetCurrentProcess(),
                    h.as_raw_handle(),
                    self.handle.as_raw_handle(),
                    &mut out,
                    0,
                    0,
                    DUPLICATE_SAME_ACCESS,
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(out as usize as u64)
        }

        /// Closes a handle previously duplicated into the process (cleanup
        /// when the client never received it).
        pub fn close_remote(&self, value: u64) {
            // SAFETY: closing a handle in another process through
            // DUPLICATE_CLOSE_SOURCE with no target is the documented way;
            // `value` was returned by `duplicate`.
            unsafe {
                DuplicateHandle(
                    self.handle.as_raw_handle(),
                    value as usize as Handle,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    0,
                    DUPLICATE_CLOSE_SOURCE,
                );
            }
        }
    }

    /// Takes ownership of a handle value received from the service.
    ///
    /// # Safety
    /// `value` must be a handle duplicated into this process for us, not
    /// owned by anything else.
    pub unsafe fn handle_from_value(value: u64) -> OwnedHandle {
        // SAFETY: guaranteed by the caller.
        unsafe { OwnedHandle::from_raw_handle(value as usize as Handle) }
    }

    fn port(dw: u32) -> u16 {
        u16::from_be(dw as u16)
    }

    /// Process id owning the TCP connection whose local endpoint is `local`
    /// and remote endpoint is `remote` (as seen from that process), from
    /// the system TCP table. `None` when no such connection exists.
    pub fn tcp_owner_pid(local: SocketAddr, remote: SocketAddr) -> io::Result<Option<u32>> {
        let af = if local.is_ipv4() { AF_INET } else { AF_INET6 };
        let mut size: u32 = 0;
        let mut buf: Vec<u64> = Vec::new();
        loop {
            // SAFETY: `buf` holds at least `size` bytes (or is empty with
            // size 0, the documented way to query the size).
            let r = unsafe {
                GetExtendedTcpTable(
                    buf.as_mut_ptr() as *mut c_void,
                    &mut size,
                    0,
                    af,
                    TCP_TABLE_OWNER_PID_CONNECTIONS,
                    0,
                )
            };
            match r {
                NO_ERROR => break,
                ERROR_INSUFFICIENT_BUFFER => buf = vec![0u64; (size as usize).div_ceil(8) + 64],
                e => return Err(io::Error::from_raw_os_error(e as i32)),
            }
        }
        let bytes = &buf[..];
        // SAFETY: the table is a `u32` count followed by `count` rows; we
        // bound every access by `size`.
        let raw = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u8, size as usize) };
        let rd = |off: usize| -> Option<u32> {
            raw.get(off..off + 4).map(|b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        };
        let n = rd(0).unwrap_or(0) as usize;
        match (local, remote) {
            (SocketAddr::V4(l), SocketAddr::V4(r)) => {
                // MIB_TCPROW_OWNER_PID: state, laddr, lport, raddr, rport, pid.
                for i in 0..n {
                    let o = 4 + i * 24;
                    let (Some(la), Some(lp), Some(ra), Some(rp), Some(pid)) =
                        (rd(o + 4), rd(o + 8), rd(o + 12), rd(o + 16), rd(o + 20))
                    else {
                        break;
                    };
                    if la.to_ne_bytes() == l.ip().octets()
                        && port(lp) == l.port()
                        && ra.to_ne_bytes() == r.ip().octets()
                        && port(rp) == r.port()
                    {
                        return Ok(Some(pid));
                    }
                }
            }
            (SocketAddr::V6(l), SocketAddr::V6(r)) => {
                // MIB_TCP6ROW_OWNER_PID: laddr[16], lscope, lport, raddr[16],
                // rscope, rport, state, pid (56 bytes, after a 4-byte count).
                for i in 0..n {
                    let o = 4 + i * 56;
                    let Some(row) = raw.get(o..o + 56) else { break };
                    let la = &row[0..16];
                    let ra = &row[24..40];
                    let (Some(lp), Some(rp), Some(pid)) = (rd(o + 20), rd(o + 44), rd(o + 52))
                    else {
                        break;
                    };
                    if la == l.ip().octets()
                        && port(lp) == l.port()
                        && ra == r.ip().octets()
                        && port(rp) == r.port()
                    {
                        return Ok(Some(pid));
                    }
                }
            }
            _ => {}
        }
        Ok(None)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn owner_of_own_connection() {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let c = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
            let (_s, peer) = l.accept().unwrap();
            let pid = tcp_owner_pid(peer, l.local_addr().unwrap()).unwrap();
            assert_eq!(pid, Some(std::process::id()));
            assert_eq!(peer, c.local_addr().unwrap());
            let other: SocketAddr = "127.0.0.1:1".parse().unwrap();
            assert_eq!(tcp_owner_pid(other, l.local_addr().unwrap()).unwrap(), None);
        }

        #[test]
        fn duplicate_into_self() {
            let p = TargetProcess::open(std::process::id()).unwrap();
            let f = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
            let v = p.duplicate(std::os::windows::io::AsHandle::as_handle(&f)).unwrap();
            // SAFETY: `v` is a fresh duplicate owned by nobody else.
            let h = unsafe { handle_from_value(v) };
            let f2 = std::fs::File::from(h);
            assert!(f2.metadata().unwrap().len() > 0);
        }
    }
}

#[cfg(unix)]
mod unix {
    use std::io;
    use std::os::fd::{FromRawFd, OwnedFd, RawFd};

    /// Most descriptors accepted in one message.
    pub const MAX_FDS: usize = 253;

    #[cfg(any(target_os = "linux", target_os = "android"))]
    const SEND_FLAGS: libc::c_int = libc::MSG_NOSIGNAL;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const SEND_FLAGS: libc::c_int = 0;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const RECV_FLAGS: libc::c_int = libc::MSG_CMSG_CLOEXEC;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const RECV_FLAGS: libc::c_int = 0;

    /// Sends `data` with `fds` attached (`SCM_RIGHTS`) on a connected Unix
    /// stream socket; returns the number of data bytes sent (the
    /// descriptors travel with the first byte).
    pub fn send_with_fds(sock: RawFd, data: &[u8], fds: &[RawFd]) -> io::Result<usize> {
        if fds.len() > MAX_FDS || data.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad SCM_RIGHTS message"));
        }
        let fd_bytes = std::mem::size_of_val(fds) as u32;
        // SAFETY: CMSG_SPACE is a pure size computation.
        let space = unsafe { libc::CMSG_SPACE(fd_bytes) } as usize;
        let mut control = vec![0u64; space.div_ceil(8)];
        let mut iov =
            libc::iovec { iov_base: data.as_ptr() as *mut libc::c_void, iov_len: data.len() };
        // SAFETY: zeroed msghdr is valid; fields are set below.
        let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        if !fds.is_empty() {
            msg.msg_control = control.as_mut_ptr() as *mut libc::c_void;
            msg.msg_controllen = space as _;
            // SAFETY: the control buffer holds CMSG_SPACE(fd_bytes) bytes, so
            // the first header and its data fit.
            unsafe {
                let c = libc::CMSG_FIRSTHDR(&msg);
                (*c).cmsg_level = libc::SOL_SOCKET;
                (*c).cmsg_type = libc::SCM_RIGHTS;
                (*c).cmsg_len = libc::CMSG_LEN(fd_bytes) as _;
                std::ptr::copy_nonoverlapping(
                    fds.as_ptr() as *const u8,
                    libc::CMSG_DATA(c),
                    fd_bytes as usize,
                );
            }
        }
        // SAFETY: `msg` points to live buffers for the duration of the call.
        let n = unsafe { libc::sendmsg(sock, &msg, SEND_FLAGS) };
        if n < 0 { Err(io::Error::last_os_error()) } else { Ok(n as usize) }
    }

    /// Receives data into `buf` and any `SCM_RIGHTS` descriptors attached
    /// to it (at most [`MAX_FDS`]); `(0, [])` at end of stream.
    pub fn recv_with_fds(sock: RawFd, buf: &mut [u8]) -> io::Result<(usize, Vec<OwnedFd>)> {
        let fd_bytes = (MAX_FDS * std::mem::size_of::<RawFd>()) as u32;
        // SAFETY: pure size computation.
        let space = unsafe { libc::CMSG_SPACE(fd_bytes) } as usize;
        let mut control = vec![0u64; space.div_ceil(8)];
        let mut iov =
            libc::iovec { iov_base: buf.as_mut_ptr() as *mut libc::c_void, iov_len: buf.len() };
        // SAFETY: zeroed msghdr is valid; fields are set below.
        let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control.as_mut_ptr() as *mut libc::c_void;
        msg.msg_controllen = space as _;
        // SAFETY: `msg` points to live, writable buffers.
        let n = unsafe { libc::recvmsg(sock, &mut msg, RECV_FLAGS) };
        if n < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut fds = Vec::new();
        // SAFETY: the kernel filled `msg_control` with valid headers within
        // `msg_controllen`; the CMSG_* helpers stay inside it.
        unsafe {
            let mut c = libc::CMSG_FIRSTHDR(&msg);
            while !c.is_null() {
                if (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                    let data = libc::CMSG_DATA(c);
                    let len = (*c).cmsg_len as usize - (data as usize - c as usize);
                    let count = len / std::mem::size_of::<RawFd>();
                    for i in 0..count {
                        let fd = std::ptr::read_unaligned((data as *const RawFd).add(i));
                        fds.push(OwnedFd::from_raw_fd(fd));
                    }
                }
                c = libc::CMSG_NXTHDR(&msg, c);
            }
        }
        if msg.msg_flags & libc::MSG_CTRUNC != 0 {
            return Err(io::Error::other("SCM_RIGHTS descriptors truncated"));
        }
        Ok((n as usize, fds))
    }

    /// Duplicates descriptor `fd` of process `pid` into this process
    /// (`pidfd_open` + `pidfd_getfd`, Linux 5.6+). Needs ptrace permission
    /// over `pid`.
    #[cfg(target_os = "linux")]
    pub fn pidfd_getfd(pid: u32, fd: i32) -> io::Result<OwnedFd> {
        // SAFETY: raw syscalls with plain integer arguments; results checked.
        unsafe {
            let pidfd = libc::syscall(libc::SYS_pidfd_open, pid as libc::pid_t, 0);
            if pidfd < 0 {
                return Err(io::Error::last_os_error());
            }
            let pidfd = OwnedFd::from_raw_fd(pidfd as RawFd);
            let got = libc::syscall(
                libc::SYS_pidfd_getfd,
                std::os::fd::AsRawFd::as_raw_fd(&pidfd),
                fd,
                0,
            );
            if got < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(OwnedFd::from_raw_fd(got as RawFd))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::io::{Read, Seek, Write};
        use std::os::fd::AsRawFd;

        #[test]
        fn scm_rights_roundtrip() {
            let (a, b) = std::os::unix::net::UnixStream::pair().unwrap();
            let mut f = tempfile();
            f.write_all(b"hello").unwrap();
            let n = send_with_fds(a.as_raw_fd(), b"x\n", &[f.as_raw_fd()]).unwrap();
            assert_eq!(n, 2);
            let mut buf = [0u8; 16];
            let (n, fds) = recv_with_fds(b.as_raw_fd(), &mut buf).unwrap();
            assert_eq!(&buf[..n], b"x\n");
            assert_eq!(fds.len(), 1);
            let mut g = std::fs::File::from(fds.into_iter().next().unwrap());
            g.rewind().unwrap();
            let mut s = String::new();
            g.read_to_string(&mut s).unwrap();
            assert_eq!(s, "hello");
        }

        fn tempfile() -> std::fs::File {
            let p = std::env::temp_dir().join(format!("ct-scm-{}", std::process::id()));
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&p)
                .unwrap();
            let _ = std::fs::remove_file(&p);
            f
        }
    }
}
