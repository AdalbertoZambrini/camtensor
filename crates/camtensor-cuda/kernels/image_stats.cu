// camtensor image statistics kernel.
//
// One block per image of a batch tensor (e.g. 112x112 object crops).
// For every pixel of a rectangular window (at least one pixel inside the
// image border) the block computes the luma
//   L = w[0] * p0 + w[1] * p1 + w[2] * p2,  p_c = v_c * inv_a[c] + inv_b[c]
// (v: stored tensor value, p: pixel value 0..255 before normalisation) and
// the 4-neighbour Laplacian
//   lap = 4 L(x, y) - L(x-1, y) - L(x+1, y) - L(x, y-1) - L(x, y+1).
// Output per image (4 floats): variance of the Laplacian (sharpness), mean
// luma (brightness), standard deviation of the luma (contrast) and the
// number of pixels in the window.
//
// The CPU fallback (`camtensor::track::image_stats_host`) evaluates the same
// per-pixel expressions in f32 and accumulates in f64.
//
// Compiled to PTX by `cargo run -p xtask -- ptx` (NVRTC, compute_52,
// --fmad=false). No headers: the PTX must build without a CUDA toolkit.

#define CT_STATS_THREADS 256

// Element types (same codes as the preprocessing kernel).
#define CT_U8 0
#define CT_F16 1
#define CT_F32 2

// Mirrors `StatsParams` in image_stats.rs (offsets asserted there).
struct CtStatsParams {
    unsigned long long src;   // first image
    unsigned long long dst;   // 4 floats per image
    int n_images;
    int width, height, channels;
    int nhwc;
    int dtype;
    int x0, y0, x1, y1;       // window [x0, x1) x [y0, y1)
    float inv_a[3];
    float inv_b[3];
    float luma_w[3];
    int reserved;
};

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float load_elem(const CtStatsParams& p, unsigned long long base,
                                           long long idx) {
    if (p.dtype == CT_U8) {
        return (float)((const unsigned char*)base)[idx];
    } else if (p.dtype == CT_F16) {
        return f16_to_f32(((const unsigned short*)base)[idx]);
    }
    return ((const float*)base)[idx];
}

__device__ __forceinline__ float luma(const CtStatsParams& p, unsigned long long base, int x,
                                      int y) {
    const long long plane = (long long)p.width * p.height;
    float l = 0.0f;
    for (int c = 0; c < p.channels; ++c) {
        long long idx = p.nhwc ? ((long long)y * p.width + x) * p.channels + c
                               : (long long)c * plane + (long long)y * p.width + x;
        float v = load_elem(p, base, idx);
        float px = v * p.inv_a[c] + p.inv_b[c];
        l = l + p.luma_w[c] * px;
    }
    return l;
}

extern "C" __global__ void ct_image_stats(const CtStatsParams p) {
    const int img = blockIdx.x;
    if (img >= p.n_images) return;
    const int elem = p.dtype == CT_U8 ? 1 : (p.dtype == CT_F16 ? 2 : 4);
    const unsigned long long base =
        p.src + (unsigned long long)img * p.width * p.height * p.channels * elem;
    const int ww = p.x1 - p.x0;
    const int wh = p.y1 - p.y0;
    const int count = ww > 0 && wh > 0 ? ww * wh : 0;

    double s_lap = 0.0, s_lap2 = 0.0, s_l = 0.0, s_l2 = 0.0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int x = p.x0 + i % ww;
        const int y = p.y0 + i / ww;
        const float c = luma(p, base, x, y);
        const float lap = 4.0f * c - luma(p, base, x - 1, y) - luma(p, base, x + 1, y) -
                          luma(p, base, x, y - 1) - luma(p, base, x, y + 1);
        s_lap += (double)lap;
        s_lap2 += (double)lap * (double)lap;
        s_l += (double)c;
        s_l2 += (double)c * (double)c;
    }

    __shared__ double red[4][CT_STATS_THREADS];
    red[0][threadIdx.x] = s_lap;
    red[1][threadIdx.x] = s_lap2;
    red[2][threadIdx.x] = s_l;
    red[3][threadIdx.x] = s_l2;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            for (int k = 0; k < 4; ++k) red[k][threadIdx.x] += red[k][threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float* out = (float*)p.dst + img * 4;
        if (count == 0) {
            out[0] = 0.0f;
            out[1] = 0.0f;
            out[2] = 0.0f;
            out[3] = 0.0f;
            return;
        }
        const double n = (double)count;
        const double lm = red[0][0] / n;
        const double lv = red[1][0] / n - lm * lm;
        const double m = red[2][0] / n;
        const double v = red[3][0] / n - m * m;
        out[0] = (float)(lv > 0.0 ? lv : 0.0);
        out[1] = (float)m;
        out[2] = (float)sqrt(v > 0.0 ? v : 0.0);
        out[3] = (float)count;
    }
}
