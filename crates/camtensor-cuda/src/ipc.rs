//! Inter-process sharing of device memory through the CUDA virtual memory
//! management (VMM) API.
//!
//! The exporting process allocates a [`SharedBuffer`] (`cuMemCreate` with a
//! shareable handle type, `cuMemAddressReserve`, `cuMemMap`,
//! `cuMemSetAccess`) and exports an OS handle for it
//! (`cuMemExportToShareableHandle`): a file descriptor on Linux, an NT
//! handle on Windows. The handle is transferred to the other process
//! (`SCM_RIGHTS` / `pidfd_getfd` on Linux, `DuplicateHandle` on Windows;
//! not done by this module), which maps the same physical memory with
//! [`ImportedBuffer::import`]. Both processes then address the same device
//! memory; nothing goes through host memory.
//!
//! Both processes must use the same GPU: compare [`CudaDevice::uuid`].

use std::ffi::{c_int, c_void};
use std::sync::Arc;

use camtensor_core::{DeviceMemory, Error, Result};

use crate::device::CudaDevice;
use crate::error::check;
use crate::sys::driver::{self, CUmemAccessDesc, CUmemAllocationProp, CUmemLocation};

/// An owned OS handle of an exported allocation: a file descriptor on Unix,
/// an NT handle on Windows. Closed when dropped.
#[cfg(unix)]
pub type OsHandle = std::os::fd::OwnedFd;
/// An owned OS handle of an exported allocation: a file descriptor on Unix,
/// an NT handle on Windows. Closed when dropped.
#[cfg(windows)]
pub type OsHandle = std::os::windows::io::OwnedHandle;

/// Shareable handle types of VMM allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandleType {
    /// POSIX file descriptor (Linux).
    PosixFd,
    /// NT handle (Windows).
    Win32,
}

impl HandleType {
    /// The handle type of this operating system.
    pub fn native() -> Self {
        if cfg!(windows) { HandleType::Win32 } else { HandleType::PosixFd }
    }

    fn raw(self) -> c_int {
        match self {
            HandleType::PosixFd => driver::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            HandleType::Win32 => driver::CU_MEM_HANDLE_TYPE_WIN32,
        }
    }
}

/// What a device supports for inter-process sharing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IpcSupport {
    /// `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`.
    pub vmm: bool,
    /// `CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED`.
    pub posix_fd: bool,
    /// `CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED`.
    pub win32: bool,
}

impl IpcSupport {
    /// Queries the device attributes.
    pub fn query(device: &CudaDevice) -> Result<Self> {
        let api = crate::error::driver_api()?;
        let attr = |a: c_int| -> Result<bool> {
            let mut v: c_int = 0;
            check(
                // SAFETY: valid out pointer and device handle.
                unsafe { (api.cuDeviceGetAttribute)(&mut v, a, device.raw_device()) },
                "cuDeviceGetAttribute",
            )?;
            Ok(v != 0)
        };
        Ok(Self {
            vmm: attr(driver::CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)?,
            posix_fd: attr(
                driver::CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
            )?,
            win32: attr(driver::CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED)?,
        })
    }

    /// `Ok` when memory can be shared with the native handle type, otherwise
    /// an explanation.
    pub fn check_native(&self) -> std::result::Result<(), String> {
        if !self.vmm {
            return Err("the GPU or driver does not support CUDA virtual memory management".into());
        }
        let ok = match HandleType::native() {
            HandleType::PosixFd => self.posix_fd,
            HandleType::Win32 => self.win32,
        };
        if ok {
            Ok(())
        } else {
            Err(format!(
                "the driver cannot export {:?} handles for device memory",
                HandleType::native()
            ))
        }
    }
}

/// Checks that `device` can share memory with another process, with a
/// human-readable reason when it cannot.
pub fn check_support(device: &CudaDevice) -> std::result::Result<(), String> {
    if let Err(e) = driver::vmm_api() {
        return Err(format!("CUDA VMM API unavailable: {e}"));
    }
    IpcSupport::query(device).map_err(|e| e.to_string())?.check_native()
}

fn vmm() -> Result<&'static driver::VmmApi> {
    driver::vmm_api().map_err(|e| Error::unavailable(format!("CUDA VMM API unavailable: {e}")))
}

fn prop(device: &CudaDevice, handle: HandleType) -> CUmemAllocationProp {
    CUmemAllocationProp {
        type_: driver::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: handle.raw(),
        location: CUmemLocation {
            type_: driver::CU_MEM_LOCATION_TYPE_DEVICE,
            id: device.raw_device(),
        },
        win32HandleMetaData: win32_metadata(),
        allocFlags: Default::default(),
    }
}

/// `SECURITY_ATTRIBUTES` (Windows).
#[cfg(windows)]
#[repr(C)]
struct SecurityAttributes {
    n_length: u32,
    security_descriptor: *mut c_void,
    inherit_handle: i32,
}

#[cfg(windows)]
struct SyncAttributes(SecurityAttributes);

// SAFETY: immutable after initialisation; the driver only reads it.
#[cfg(windows)]
unsafe impl Sync for SyncAttributes {}

/// The driver rejects Windows allocations without security attributes
/// (`CUDA_ERROR_INVALID_VALUE`). A NULL security descriptor applies the
/// default DACL of the creating process' token (same user, SYSTEM,
/// administrators); handles are not inheritable and only reach another
/// process through an explicit `DuplicateHandle`.
#[cfg(windows)]
fn win32_metadata() -> *mut c_void {
    static ATTRS: SyncAttributes = SyncAttributes(SecurityAttributes {
        n_length: std::mem::size_of::<SecurityAttributes>() as u32,
        security_descriptor: std::ptr::null_mut(),
        inherit_handle: 0,
    });
    &ATTRS.0 as *const SecurityAttributes as *mut c_void
}

#[cfg(not(windows))]
fn win32_metadata() -> *mut c_void {
    std::ptr::null_mut()
}

/// Allocation granularity of shareable allocations on `device`: sizes are
/// rounded up to a multiple of it.
pub fn granularity(device: &CudaDevice) -> Result<usize> {
    let api = vmm()?;
    let p = prop(device, HandleType::native());
    let mut g = 0usize;
    check(
        // SAFETY: valid out pointer and property struct.
        unsafe {
            (api.cuMemGetAllocationGranularity)(
                &mut g,
                &p,
                driver::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        },
        "cuMemGetAllocationGranularity",
    )?;
    Ok(g.max(1))
}

/// Rounds `len` up to the allocation granularity of `device`.
pub fn allocation_size(device: &CudaDevice, len: usize) -> Result<usize> {
    let g = granularity(device)?;
    Ok(len.max(1).div_ceil(g) * g)
}

/// A physical allocation mapped into this process (shared by
/// [`SharedBuffer`] and [`ImportedBuffer`]).
struct Mapping {
    device: Arc<CudaDevice>,
    handle: driver::CUmemGenericAllocationHandle,
    ptr: driver::CUdeviceptr,
    size: usize,
    mapped: bool,
}

impl Mapping {
    /// Reserves an address range, maps `handle` and enables read/write
    /// access for `device`. Takes ownership of `handle` (released on error).
    fn map(
        device: &Arc<CudaDevice>,
        handle: driver::CUmemGenericAllocationHandle,
        size: usize,
    ) -> Result<Self> {
        let api = vmm()?;
        let _g = device.bind()?;
        let mut m = Mapping { device: device.clone(), handle, ptr: 0, size, mapped: false };
        let mut ptr = 0;
        check(
            // SAFETY: valid out pointer; the reservation is freed in Drop.
            unsafe { (api.cuMemAddressReserve)(&mut ptr, size, 0, 0, 0) },
            "cuMemAddressReserve",
        )?;
        m.ptr = ptr;
        // SAFETY: the range was just reserved with `size` bytes and the
        // handle refers to an allocation of at least `size` bytes.
        check(unsafe { (api.cuMemMap)(ptr, size, 0, handle, 0) }, "cuMemMap")?;
        m.mapped = true;
        let access = CUmemAccessDesc {
            location: CUmemLocation {
                type_: driver::CU_MEM_LOCATION_TYPE_DEVICE,
                id: device.raw_device(),
            },
            flags: driver::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // SAFETY: the range is mapped; one valid access descriptor.
        check(unsafe { (api.cuMemSetAccess)(ptr, size, &access, 1) }, "cuMemSetAccess")?;
        Ok(m)
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        let Ok(api) = driver::vmm_api() else { return };
        let Ok(_g) = self.device.bind() else { return };
        // SAFETY: every step undoes one successful step of `map` (or the
        // allocation/import), exactly once. Unmapping waits for nothing: the
        // owners guarantee no work still uses the range.
        unsafe {
            if self.mapped {
                (api.cuMemUnmap)(self.ptr, self.size);
            }
            if self.ptr != 0 {
                (api.cuMemAddressFree)(self.ptr, self.size);
            }
            (api.cuMemRelease)(self.handle);
        }
    }
}

/// Device memory that can be exported to another process.
///
/// Allocated with `cuMemCreate` (pinned device memory with the native
/// shareable handle type), mapped in this process with read/write access.
/// The size is rounded up to the allocation granularity
/// ([`SharedBuffer::alloc_size`]).
pub struct SharedBuffer {
    map: Mapping,
    len: usize,
}

impl std::fmt::Debug for SharedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedBuffer")
            .field("device", &self.map.device.ordinal())
            .field("ptr", &format_args!("{:#x}", self.map.ptr))
            .field("len", &self.len)
            .field("alloc_size", &self.map.size)
            .finish()
    }
}

impl SharedBuffer {
    /// Allocates `len` bytes (uninitialised) of exportable device memory.
    pub fn new(device: &Arc<CudaDevice>, len: usize) -> Result<Self> {
        let api = vmm()?;
        let size = allocation_size(device, len)?;
        let p = prop(device, HandleType::native());
        let _g = device.bind()?;
        let mut handle = 0;
        // SAFETY: valid out pointer and properties; released by `Mapping`.
        check(unsafe { (api.cuMemCreate)(&mut handle, size, &p, 0) }, "cuMemCreate")?;
        let map = Mapping::map(device, handle, size)?;
        Ok(Self { map, len })
    }

    /// Exports a new OS handle for the allocation (one per receiving
    /// process). The receiver keeps the memory alive after this buffer is
    /// dropped, until it releases its import.
    pub fn export(&self) -> Result<OsHandle> {
        let api = vmm()?;
        let ty = HandleType::native();
        #[cfg(unix)]
        {
            let mut fd: c_int = -1;
            check(
                // SAFETY: the out pointer is an `int` as required for POSIX
                // file descriptors; the allocation handle is live.
                unsafe {
                    (api.cuMemExportToShareableHandle)(
                        &mut fd as *mut c_int as *mut c_void,
                        self.map.handle,
                        ty.raw(),
                        0,
                    )
                },
                "cuMemExportToShareableHandle",
            )?;
            // SAFETY: the driver returned a new descriptor that we own.
            Ok(unsafe { <std::os::fd::OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(fd) })
        }
        #[cfg(windows)]
        {
            let mut h: *mut c_void = std::ptr::null_mut();
            check(
                // SAFETY: the out pointer is a `HANDLE` as required for NT
                // handles; the allocation handle is live.
                unsafe {
                    (api.cuMemExportToShareableHandle)(
                        &mut h as *mut *mut c_void as *mut c_void,
                        self.map.handle,
                        ty.raw(),
                        0,
                    )
                },
                "cuMemExportToShareableHandle",
            )?;
            if h.is_null() {
                return Err(Error::cuda("cuMemExportToShareableHandle returned a null handle"));
            }
            // SAFETY: the driver returned a new NT handle that we own.
            Ok(unsafe {
                <std::os::windows::io::OwnedHandle as std::os::windows::io::FromRawHandle>::from_raw_handle(h)
            })
        }
    }

    /// Size of the allocation (a multiple of the granularity), which the
    /// importer must pass to [`ImportedBuffer::import`].
    pub fn alloc_size(&self) -> usize {
        self.map.size
    }

    /// Device pointer in this process.
    pub fn device_ptr(&self) -> u64 {
        self.map.ptr
    }

    /// Requested size in bytes.
    pub fn byte_len(&self) -> usize {
        self.len
    }

    /// Owning device.
    pub fn device(&self) -> &Arc<CudaDevice> {
        &self.map.device
    }
}

impl DeviceMemory for SharedBuffer {
    fn device_ptr(&self) -> u64 {
        self.map.ptr
    }
    fn byte_len(&self) -> usize {
        self.len
    }
    fn device_ordinal(&self) -> u32 {
        self.map.device.ordinal()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Device memory of another process, mapped into this one.
pub struct ImportedBuffer {
    map: Mapping,
}

impl std::fmt::Debug for ImportedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImportedBuffer")
            .field("device", &self.map.device.ordinal())
            .field("ptr", &format_args!("{:#x}", self.map.ptr))
            .field("size", &self.map.size)
            .finish()
    }
}

impl ImportedBuffer {
    /// Imports an exported allocation of `size` bytes (the exporter's
    /// [`SharedBuffer::alloc_size`]) and maps it on `device`, which must be
    /// the exporter's GPU. The OS handle is closed afterwards.
    pub fn import(device: &Arc<CudaDevice>, handle: OsHandle, size: usize) -> Result<Self> {
        let api = vmm()?;
        let g = granularity(device)?;
        if size == 0 || !size.is_multiple_of(g) {
            return Err(Error::cuda(format!(
                "imported allocation size {size} is not a multiple of the granularity {g}"
            )));
        }
        #[cfg(unix)]
        let raw = std::os::fd::AsRawFd::as_raw_fd(&handle) as isize as *mut c_void;
        #[cfg(windows)]
        let raw = std::os::windows::io::AsRawHandle::as_raw_handle(&handle);
        let _g = device.bind()?;
        let mut alloc = 0;
        check(
            // SAFETY: `raw` is a live descriptor/handle of the native type;
            // the driver duplicates what it needs, so `handle` may be closed
            // afterwards.
            unsafe {
                (api.cuMemImportFromShareableHandle)(&mut alloc, raw, HandleType::native().raw())
            },
            "cuMemImportFromShareableHandle",
        )?;
        drop(handle);
        Ok(Self { map: Mapping::map(device, alloc, size)? })
    }

    /// Device pointer in this process.
    pub fn device_ptr(&self) -> u64 {
        self.map.ptr
    }

    /// Mapped size in bytes.
    pub fn byte_len(&self) -> usize {
        self.map.size
    }

    /// Device the memory is mapped on.
    pub fn device(&self) -> &Arc<CudaDevice> {
        &self.map.device
    }
}

impl DeviceMemory for ImportedBuffer {
    fn device_ptr(&self) -> u64 {
        self.map.ptr
    }
    fn byte_len(&self) -> usize {
        self.map.size
    }
    fn device_ordinal(&self) -> u32 {
        self.map.device.ordinal()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// SAFETY: the mapping is plain device memory owned by this value; driver
// calls bind the context first.
unsafe impl Send for Mapping {}
// SAFETY: shared access only reads plain fields.
unsafe impl Sync for Mapping {}

/// Formats a device UUID like `nvidia-smi -L` (`GPU-xxxxxxxx-xxxx-...`).
pub fn format_uuid(u: &[u8; 16]) -> String {
    let h: String = u.iter().map(|b| format!("{b:02x}")).collect();
    format!("GPU-{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
}

/// Ordinal of the local device with this UUID ([`format_uuid`] form).
pub fn find_device_by_uuid(uuid: &str) -> Result<Option<u32>> {
    for i in 0..crate::device::device_count() as u32 {
        if CudaDevice::get(i)?.uuid_string()? == uuid {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uuid_format() {
        let u = [
            0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab,
            0xcd, 0xef,
        ];
        assert_eq!(format_uuid(&u), "GPU-12345678-9abc-def0-0123-456789abcdef");
    }

    #[test]
    fn share_within_process() {
        if !crate::is_available() {
            eprintln!("skipping: no CUDA device");
            return;
        }
        let dev = CudaDevice::get(0).unwrap();
        if let Err(why) = check_support(&dev) {
            eprintln!("skipping: {why}");
            return;
        }
        let a = SharedBuffer::new(&dev, 1000).unwrap();
        assert!(a.alloc_size() >= 1000);
        let data: Vec<u8> = (0..1000).map(|i| (i % 251) as u8).collect();
        let stream = crate::CudaStream::new(&dev).unwrap();
        // SAFETY: both ranges are valid; we synchronise before `data` drops.
        unsafe { stream.memcpy_htod_async(a.device_ptr(), data.as_ptr(), 1000).unwrap() };
        stream.synchronize().unwrap();
        // Import in the same process: a second mapping of the same memory.
        let b = ImportedBuffer::import(&dev, a.export().unwrap(), a.alloc_size()).unwrap();
        assert_ne!(a.device_ptr(), b.device_ptr());
        let mut back = vec![0u8; 1000];
        // SAFETY: as above.
        unsafe { stream.memcpy_dtoh_async(back.as_mut_ptr(), b.device_ptr(), 1000).unwrap() };
        stream.synchronize().unwrap();
        assert_eq!(back, data);
        // The import keeps the memory alive after the exporter is dropped.
        drop(a);
        // SAFETY: as above.
        unsafe { stream.memcpy_dtoh_async(back.as_mut_ptr(), b.device_ptr(), 1000).unwrap() };
        stream.synchronize().unwrap();
        assert_eq!(back, data);
    }
}
