//! Explicit SIMD kernels and runtime dispatch.
//!
//! The row pipeline (`run_band`) is compiled twice: once for the baseline
//! target and, on x86_64, once inside a `#[target_feature(enable =
//! "avx2,f16c")]` function. In the second copy the plain loops (colour
//! conversion, padding, vertical blends, tap computation) are auto-vectorised
//! with 256-bit registers and the gathers and stores, which the compiler
//! cannot vectorise, use the hand-written kernels in [`avx2`].
//!
//! Every kernel performs the same IEEE operations in the same order as the
//! scalar code (no FMA contraction, same lerp order, round-to-nearest-even
//! `f16`), so the output is bit-identical to the scalar path. FMA is not
//! used on purpose: fusing `a + t * (b - a)` would change the rounding and
//! break bit-compatibility with the scalar path and the CUDA kernel (which is
//! compiled with `--fmad=false` for the same reason).
//!
//! On aarch64 NEON is part of the baseline, so the scalar loops already
//! compile to NEON; the gather-bound parts have no NEON equivalent (NEON has
//! no gather instruction) and stay scalar.
//!
//! Set `CAMTENSOR_NO_SIMD=1` to force the baseline path (e.g. to compare).

/// Whether the AVX2 path is used (detected once per process).
#[inline]
pub(crate) fn avx2_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::atomic::{AtomicU8, Ordering};
        static STATE: AtomicU8 = AtomicU8::new(0); // 0 unknown, 1 off, 2 on
        match STATE.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let on = std::env::var_os("CAMTENSOR_NO_SIMD")
                    .is_none_or(|v| v.is_empty() || v == "0")
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("f16c");
                STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
                on
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    //! AVX2 (+F16C) kernels. Callers must only invoke them after
    //! [`super::avx2_enabled`] returned `true`.

    use std::arch::x86_64::*;

    use crate::source::lerp;

    /// 8 lanes of `lerp(a, b, t)` = `a + t * (b - a)` (no FMA).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn vlerp(a: __m256, b: __m256, t: __m256) -> __m256 {
        _mm256_add_ps(a, _mm256_mul_ps(t, _mm256_sub_ps(b, a)))
    }

    /// `(g >> s) & 0xff` per 32-bit lane (`s` in bits, per lane), as `f32`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn bytes_at(g: __m256i, s: __m256i) -> __m256 {
        _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(g, s), _mm256_set1_epi32(0xff)))
    }

    /// `pshufb` mask moving byte `b` of every 32-bit lane to its low byte
    /// and zeroing the rest.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn byte_mask(b: usize) -> __m256i {
        let m = |j: i32| 0x8080_8000u32 as i32 | (4 * j + b as i32);
        _mm256_setr_epi32(m(0), m(1), m(2), m(3), m(0), m(1), m(2), m(3))
    }

    /// The byte selected by `mask` (see [`byte_mask`]) of every lane, as `f32`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pick(g: __m256i, mask: __m256i) -> __m256 {
        _mm256_cvtepi32_ps(_mm256_shuffle_epi8(g, mask))
    }

    /// `s + 8 * k` per lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn shift_k(s: __m256i, k: usize) -> __m256i {
        _mm256_add_epi32(s, _mm256_set1_epi32(8 * k as i32))
    }

    /// Whether a buffer of `len` bytes can be sampled by the kernels with
    /// byte offsets up to `max_off` (gather indices are signed 32-bit).
    #[inline]
    pub(crate) fn usable(max_off: usize, len: usize) -> bool {
        len >= 4 && max_off <= i32::MAX as usize
    }

    /// `lim` for [`gather`]: the last word start of a `len`-byte buffer
    /// (`len >= 4`), capped to the largest gather offset (offsets never
    /// exceed it, so the cap only matters for buffers that are not clamped).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn lim_vec(len: usize) -> __m256i {
        _mm256_set1_epi32((len - 4).min(i32::MAX as usize) as i32)
    }

    /// 32-bit words at byte offsets `off[lane]` of `base`, plus the shift
    /// (in bits) at which the byte at `off` sits in its word. Offsets above
    /// `lim = len - 4` are lowered to `lim` when `CLAMP` (the word then ends
    /// at the last byte of the buffer), so no lane reads past `len`.
    ///
    /// # Safety
    /// `lim + 4` bytes must be readable at `base`; without `CLAMP` every
    /// offset must be `<= lim`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather<const CLAMP: bool>(
        base: *const u8,
        off: __m256i,
        lim: __m256i,
    ) -> (__m256i, __m256i) {
        let (at, sh) = if CLAMP {
            let at = _mm256_min_epu32(off, lim);
            (at, _mm256_slli_epi32::<3>(_mm256_sub_epi32(off, at)))
        } else {
            (off, _mm256_setzero_si256())
        };
        // SAFETY: `at <= lim` (forwarded caller contract); scale 1 means
        // byte offsets.
        (unsafe { _mm256_i32gather_epi32::<1>(base.cast(), at) }, sh)
    }

    /// Separable bilinear sampling of `N` interleaved components:
    /// `out[k][i]` from bytes `r*[idx[i] + k]` and `r*[idx[i] + d + k]`.
    /// `YFIRST` blends vertically first (`lerp(lerp(p00, p10, fy),
    /// lerp(p01, p11, fy), fx)`, the scalar row-blend path); otherwise
    /// horizontally first (the scalar direct-gather path).
    ///
    /// # Safety
    /// Every `idx[i] <= max`, `max + d + N <= r0.len(), r1.len()` and
    /// `usable(max + d, ..)` for both rows (asserted).
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn sep_bilinear<const N: usize, const YFIRST: bool>(
        r0: &[u8],
        r1: &[u8],
        idx: &[u32],
        fx: &[f32],
        fy: f32,
        d: usize,
        max: usize,
        out: [&mut [f32]; N],
    ) {
        let len = r0.len().min(r1.len());
        assert!(N <= 3 && max + d + N <= len && usable(max + d, len));
        // SAFETY: forwarded; `lim = len - 4` bytes plus a word are readable
        // in both rows.
        unsafe {
            if max + d + 4 <= len {
                sep_bilinear_impl::<N, YFIRST, false>(r0, r1, idx, fx, fy, d, len, out)
            } else {
                sep_bilinear_impl::<N, YFIRST, true>(r0, r1, idx, fx, fy, d, len, out)
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sep_bilinear_impl<const N: usize, const YFIRST: bool, const CLAMP: bool>(
        r0: &[u8],
        r1: &[u8],
        idx: &[u32],
        fx: &[f32],
        fy: f32,
        d: usize,
        len: usize,
        out: [&mut [f32]; N],
    ) {
        let n = idx.len();
        assert!(fx.len() == n);
        for o in &out {
            assert!(o.len() >= n);
        }
        let mut out = out;
        // With `d + N <= 4` one 32-bit word holds both horizontal taps.
        let one = d + N <= 4;
        let (p0, p1) = (r0.as_ptr(), r1.as_ptr());
        let lim = lim_vec(len);
        let (vfy, vd) = (_mm256_set1_ps(fy), _mm256_set1_epi32(d as i32));
        let vsd = _mm256_set1_epi32(8 * d as i32);
        let masks = [byte_mask(0), byte_mask(1), byte_mask(2), byte_mask(3)];
        let sh = if one { d } else { 0 };
        let n8 = n & !7;
        let mut i = 0;
        while i < n8 {
            // SAFETY: `i + 8 <= n` and both slices hold `n` elements.
            let (vi, vfx) = unsafe {
                (
                    _mm256_loadu_si256(idx.as_ptr().add(i).cast()),
                    _mm256_loadu_ps(fx.as_ptr().add(i)),
                )
            };
            // SAFETY: offsets are `<= max + d`; with `CLAMP` they are lowered
            // to `lim`, otherwise `max + d + 4 <= len` (checked by the caller).
            // Every byte extracted below is a real tap (`< max + d + N <=
            // len`) inside the loaded word.
            let ((g00, s00), (g10, s10), (g01, s01), (g11, s11)) = unsafe {
                let (a, b) = (gather::<CLAMP>(p0, vi, lim), gather::<CLAMP>(p1, vi, lim));
                if one {
                    let (sa, sb) = (_mm256_add_epi32(a.1, vsd), _mm256_add_epi32(b.1, vsd));
                    (a, b, (a.0, sa), (b.0, sb))
                } else {
                    let vi2 = _mm256_add_epi32(vi, vd);
                    (a, b, gather::<CLAMP>(p0, vi2, lim), gather::<CLAMP>(p1, vi2, lim))
                }
            };
            for (k, o) in out.iter_mut().enumerate() {
                let (a00, a10, a01, a11) = if CLAMP {
                    (
                        bytes_at(g00, shift_k(s00, k)),
                        bytes_at(g10, shift_k(s10, k)),
                        bytes_at(g01, shift_k(s01, k)),
                        bytes_at(g11, shift_k(s11, k)),
                    )
                } else {
                    // Constant byte positions: one `pshufb` per tap instead of
                    // shift + mask. `k + sh <= 3` (`d + N <= 4` when `one`);
                    // `min` only elides the bounds check.
                    let (m0, m1) = (masks[k], masks[(k + sh).min(3)]);
                    (pick(g00, m0), pick(g10, m0), pick(g01, m1), pick(g11, m1))
                };
                let v = if YFIRST {
                    vlerp(vlerp(a00, a10, vfy), vlerp(a01, a11, vfy), vfx)
                } else {
                    vlerp(vlerp(a00, a01, vfx), vlerp(a10, a11, vfx), vfy)
                };
                // SAFETY: `i + 8 <= n <= o.len()`.
                unsafe { _mm256_storeu_ps(o.as_mut_ptr().add(i), v) };
            }
            i += 8;
        }
        for i in n8..n {
            let a = idx[i] as usize;
            for (k, o) in out.iter_mut().enumerate() {
                let (a00, a01) = (r0[a + k] as f32, r0[a + d + k] as f32);
                let (a10, a11) = (r1[a + k] as f32, r1[a + d + k] as f32);
                o[i] = if YFIRST {
                    lerp(lerp(a00, a10, fy), lerp(a01, a11, fy), fx[i])
                } else {
                    lerp(lerp(a00, a01, fx[i]), lerp(a10, a11, fx[i]), fy)
                };
            }
        }
    }

    /// Nearest-neighbour sampling: `out[k][i] = row[idx[i] + k]`.
    ///
    /// # Safety
    /// Every `idx[i] <= max`, `max + N <= row.len()` and
    /// `usable(max, row.len())` (asserted).
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn sep_nearest<const N: usize>(
        row: &[u8],
        idx: &[u32],
        max: usize,
        out: [&mut [f32]; N],
    ) {
        let len = row.len();
        assert!(N <= 3 && max + N <= len && usable(max, len));
        // SAFETY: forwarded.
        unsafe {
            if max + 4 <= len {
                sep_nearest_impl::<N, false>(row, idx, out)
            } else {
                sep_nearest_impl::<N, true>(row, idx, out)
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sep_nearest_impl<const N: usize, const CLAMP: bool>(
        row: &[u8],
        idx: &[u32],
        out: [&mut [f32]; N],
    ) {
        let n = idx.len();
        for o in &out {
            assert!(o.len() >= n);
        }
        let mut out = out;
        let lim = lim_vec(row.len());
        let n8 = n & !7;
        let mut i = 0;
        while i < n8 {
            // SAFETY: `i + 8 <= n`; offsets are `<= max` and either `max + 4
            // <= len` or clamped to `lim` (see `sep_nearest`).
            let (g, s) = unsafe {
                gather::<CLAMP>(row.as_ptr(), _mm256_loadu_si256(idx.as_ptr().add(i).cast()), lim)
            };
            for (k, o) in out.iter_mut().enumerate() {
                // SAFETY: `i + 8 <= n <= o.len()`.
                unsafe { _mm256_storeu_ps(o.as_mut_ptr().add(i), bytes_at(g, shift_k(s, k))) };
            }
            i += 8;
        }
        for i in n8..n {
            for (k, o) in out.iter_mut().enumerate() {
                o[i] = row[idx[i] as usize + k] as f32;
            }
        }
    }

    /// General-path bilinear gather (see `Chan::gather`): samples at byte
    /// offsets `o`, `o + dx`, `o + dy`, `o + dx + dy` of `data`, blended
    /// horizontally first. `step` is the sample stride (`dx` is 0 or `step`).
    ///
    /// # Safety
    /// For every `i`, `o[i] + dx[i] + dy[i] <= max`, `dx[i] <= step`;
    /// `max + N <= data.len()` and `usable(max, data.len())` (asserted).
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn gather2d<const N: usize>(
        data: &[u8],
        step: usize,
        o: &[u32],
        dx: &[u32],
        dy: &[u32],
        fx: &[f32],
        fy: &[f32],
        max: usize,
        out: [&mut [f32]; N],
    ) {
        let len = data.len();
        assert!(N <= 3 && max + N <= len && usable(max, len));
        // SAFETY: forwarded.
        unsafe {
            if max + 4 <= len {
                gather2d_impl::<N, false>(data, step, o, dx, dy, fx, fy, out)
            } else {
                gather2d_impl::<N, true>(data, step, o, dx, dy, fx, fy, out)
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gather2d_impl<const N: usize, const CLAMP: bool>(
        data: &[u8],
        step: usize,
        o: &[u32],
        dx: &[u32],
        dy: &[u32],
        fx: &[f32],
        fy: &[f32],
        out: [&mut [f32]; N],
    ) {
        let n = o.len();
        assert!(dx.len() == n && dy.len() == n && fx.len() == n && fy.len() == n);
        for o in &out {
            assert!(o.len() >= n);
        }
        let mut out = out;
        let one = step + N <= 4;
        let p = data.as_ptr();
        let lim = lim_vec(data.len());
        let n8 = n & !7;
        let mut i = 0;
        while i < n8 {
            // SAFETY: `i + 8 <= n` for all five arrays.
            let (vo, vdx, vdy, vfx, vfy) = unsafe {
                (
                    _mm256_loadu_si256(o.as_ptr().add(i).cast()),
                    _mm256_loadu_si256(dx.as_ptr().add(i).cast()),
                    _mm256_loadu_si256(dy.as_ptr().add(i).cast()),
                    _mm256_loadu_ps(fx.as_ptr().add(i)),
                    _mm256_loadu_ps(fy.as_ptr().add(i)),
                )
            };
            let vc = _mm256_add_epi32(vo, vdy);
            // SAFETY: every offset is `<= o + dx + dy <= max`; either
            // `max + 4 <= len` or offsets are clamped to `lim` (see
            // `gather2d`). Every byte extracted is a real tap (`<= max + N -
            // 1 < len`) inside its loaded word (`dx + k <= 3` when `one`).
            let ((g00, s00), (g10, s10), (g01, s01), (g11, s11)) = unsafe {
                let (a, b) = (gather::<CLAMP>(p, vo, lim), gather::<CLAMP>(p, vc, lim));
                if one {
                    let sdx = _mm256_slli_epi32::<3>(vdx);
                    let (sa, sb) = (_mm256_add_epi32(a.1, sdx), _mm256_add_epi32(b.1, sdx));
                    (a, b, (a.0, sa), (b.0, sb))
                } else {
                    let (r, e) = (_mm256_add_epi32(vo, vdx), _mm256_add_epi32(vc, vdx));
                    (a, b, gather::<CLAMP>(p, r, lim), gather::<CLAMP>(p, e, lim))
                }
            };
            for (k, out) in out.iter_mut().enumerate() {
                let (a00, a01) = (bytes_at(g00, shift_k(s00, k)), bytes_at(g01, shift_k(s01, k)));
                let (a10, a11) = (bytes_at(g10, shift_k(s10, k)), bytes_at(g11, shift_k(s11, k)));
                let v = vlerp(vlerp(a00, a01, vfx), vlerp(a10, a11, vfx), vfy);
                // SAFETY: `i + 8 <= n <= out.len()`.
                unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i), v) };
            }
            i += 8;
        }
        for i in n8..n {
            let a = o[i] as usize;
            let (b, c) = (a + dx[i] as usize, a + dy[i] as usize);
            let e = c + dx[i] as usize;
            for (k, out) in out.iter_mut().enumerate() {
                let top = lerp(data[a + k] as f32, data[b + k] as f32, fx[i]);
                let bot = lerp(data[c + k] as f32, data[e + k] as f32, fx[i]);
                out[i] = lerp(top, bot, fy[i]);
            }
        }
    }

    /// `dst[i] = (src[i] * a + b) as f32`, native byte order.
    #[target_feature(enable = "avx2")]
    pub(crate) fn write_f32(src: &[f32], a: f32, b: f32, dst: &mut [u8]) {
        let n = src.len();
        assert!(dst.len() >= 4 * n);
        let (va, vb) = (_mm256_set1_ps(a), _mm256_set1_ps(b));
        let n8 = n & !7;
        let mut i = 0;
        while i < n8 {
            // SAFETY: `i + 8 <= n`; `dst` holds `4 * n` bytes (unaligned store).
            unsafe {
                let v = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i)), va), vb);
                _mm256_storeu_ps(dst.as_mut_ptr().add(4 * i).cast(), v);
            }
            i += 8;
        }
        for i in n8..n {
            dst[4 * i..4 * i + 4].copy_from_slice(&(src[i] * a + b).to_ne_bytes());
        }
    }

    /// `dst[i] = f16(src[i] * a + b)` (round to nearest even), native order.
    #[target_feature(enable = "avx2,f16c")]
    pub(crate) fn write_f16(src: &[f32], a: f32, b: f32, dst: &mut [u8]) {
        let n = src.len();
        assert!(dst.len() >= 2 * n);
        let (va, vb) = (_mm256_set1_ps(a), _mm256_set1_ps(b));
        let n8 = n & !7;
        let mut i = 0;
        while i < n8 {
            // SAFETY: `i + 8 <= n`; `dst` holds `2 * n` bytes (unaligned store).
            unsafe {
                let v = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i)), va), vb);
                let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
                _mm_storeu_si128(dst.as_mut_ptr().add(2 * i).cast(), h);
            }
            i += 8;
        }
        for i in n8..n {
            let h = half::f16::from_f32(src[i] * a + b);
            dst[2 * i..2 * i + 2].copy_from_slice(&h.to_bits().to_ne_bytes());
        }
    }

    /// `dst[i] = floor(clamp(src[i] * a + b, 0, 255) + 0.5)` as `u8`.
    #[target_feature(enable = "avx2")]
    pub(crate) fn write_u8(src: &[f32], a: f32, b: f32, dst: &mut [u8]) {
        let n = src.len();
        assert!(dst.len() >= n);
        let (va, vb) = (_mm256_set1_ps(a), _mm256_set1_ps(b));
        let (lo, hi, half) = (_mm256_setzero_ps(), _mm256_set1_ps(255.0), _mm256_set1_ps(0.5));
        let n32 = n & !31;
        let mut i = 0;
        while i < n32 {
            let mut q = [_mm256_setzero_si256(); 4];
            for (j, q) in q.iter_mut().enumerate() {
                // SAFETY: `i + 32 <= n`.
                let v = unsafe { _mm256_loadu_ps(src.as_ptr().add(i + 8 * j)) };
                let v = _mm256_add_ps(_mm256_mul_ps(v, va), vb);
                // `max(v, 0)` maps NaN to 0 like the scalar saturating cast.
                let v = _mm256_add_ps(_mm256_min_ps(_mm256_max_ps(v, lo), hi), half);
                *q = _mm256_cvttps_epi32(v);
            }
            // Pack 4 x 8 i32 (0..=255) into 32 bytes, restoring lane order.
            let w0 = _mm256_packs_epi32(q[0], q[1]);
            let w1 = _mm256_packs_epi32(q[2], q[3]);
            let b8 = _mm256_packus_epi16(w0, w1);
            let b8 = _mm256_permutevar8x32_epi32(b8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            // SAFETY: `i + 32 <= n <= dst.len()`.
            unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), b8) };
            i += 32;
        }
        for i in n32..n {
            dst[i] = ((src[i] * a + b).clamp(0.0, 255.0) + 0.5) as u8;
        }
    }
}
