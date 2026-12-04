//! ONVIF discovery for C.

use std::ffi::{CString, c_char};

use crate::{cstr, set_error};

/// Optional C string (null allowed).
///
/// # Safety
/// `p` is null or a valid NUL-terminated string.
unsafe fn opt_str(p: *const c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    // SAFETY: non-null, valid per the caller.
    unsafe { cstr(p) }.map(str::to_owned)
}

/// ONVIF WS-Discovery (blocks for `timeout_s`); with `user` (may be null)
/// also device information, profiles and stream URIs. Returns a JSON
/// array to free with `ct_string_free`, or null on error.
///
/// # Safety
/// `user` and `password` are null or valid NUL-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ct_discover_onvif_json(
    timeout_s: f64,
    user: *const c_char,
    password: *const c_char,
) -> *mut c_char {
    if !timeout_s.is_finite() || timeout_s <= 0.0 || timeout_s > 600.0 {
        set_error("timeout_s must be in (0, 600]");
        return std::ptr::null_mut();
    }
    let opts = camtensor::onvif::DiscoverOptions {
        timeout: std::time::Duration::from_secs_f64(timeout_s),
        // SAFETY: valid or null per the caller.
        username: unsafe { opt_str(user) },
        // SAFETY: as above.
        password: unsafe { opt_str(password) },
        ..Default::default()
    };
    match camtensor::discover_onvif(&opts) {
        Ok(d) => {
            let s = serde_json::to_string(&d).unwrap_or_default();
            CString::new(s).map(CString::into_raw).unwrap_or(std::ptr::null_mut())
        }
        Err(e) => {
            set_error(e);
            std::ptr::null_mut()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_timeout() {
        // SAFETY: null strings are allowed.
        let p = unsafe { ct_discover_onvif_json(-1.0, std::ptr::null(), std::ptr::null()) };
        assert!(p.is_null());
    }
}
