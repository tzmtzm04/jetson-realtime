/* libjpeg h2v1 fancy upsample，再按 jdcolor.c 的整数矩阵转 RGB。 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>

#include "nvmm_cpu_letterbox.h"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define ROUTE2_NEON 1
#endif

#define SCALEBITS 16
#define ONE_HALF (1 << (SCALEBITS - 1))

static int g_ready = 0;
static int g_crr[256];
static int g_cbb[256];
static int g_crg[256];
static int g_cbg[256];
static int g_coef_crr;
static int g_coef_cbb;
static int g_coef_crg;
static int g_coef_cbg;

static int fix_to_int(double x) {
    return (int)(x * (double)(1 << SCALEBITS) + 0.5);
}

static void init_tables(void) {
    int crr = fix_to_int(1.40200);
    int cbb = fix_to_int(1.77200);
    int crg = -fix_to_int(0.71414);
    int cbg = -fix_to_int(0.34414);
    int i;
    g_coef_crr = crr;
    g_coef_cbb = cbb;
    g_coef_crg = crg;
    g_coef_cbg = cbg;
    for (i = 0; i < 256; i++) {
        int x = i - 128;
        g_crr[i] = (crr * x + ONE_HALF) >> SCALEBITS;
        g_cbb[i] = (cbb * x + ONE_HALF) >> SCALEBITS;
        g_crg[i] = crg * x;
        g_cbg[i] = cbg * x + ONE_HALF;
    }
    g_ready = 1;
}

static uint8_t clip_u8(int v) {
    if (v < 0) {
        return 0;
    }
    if (v > 255) {
        return 255;
    }
    return (uint8_t)v;
}

#ifdef ROUTE2_NEON
static int32x4_t widen_lo(uint8x8_t v) {
    uint16x8_t w = vmovl_u8(v);
    return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w)));
}

static int32x4_t widen_hi(uint8x8_t v) {
    uint16x8_t w = vmovl_u8(v);
    return vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(w)));
}

static int32x4_t clip_s32(int32x4_t v) {
    v = vmaxq_s32(v, vdupq_n_s32(0));
    return vminq_s32(v, vdupq_n_s32(255));
}

static uint8x8_t pack_u8(int32x4_t lo, int32x4_t hi) {
    return vmovn_u16(vcombine_u16(vqmovun_s32(lo), vqmovun_s32(hi)));
}

static void color_row_neon(
    const uint8_t* yrow, const uint8_t* cb_up, const uint8_t* cr_up, uint8_t* dst, int width) {
    int x = 0;
    int32_t crr = g_coef_crr;
    int32_t cbb = g_coef_cbb;
    int32_t crg = g_coef_crg;
    int32_t cbg = g_coef_cbg;
    int32x4_t half = vdupq_n_s32(ONE_HALF);
    int32x4_t bias = vdupq_n_s32(128);
    for (; x + 8 <= width; x += 8) {
        uint8x8_t y8 = vld1_u8(yrow + x);
        uint8x8_t cb8 = vld1_u8(cb_up + x);
        uint8x8_t cr8 = vld1_u8(cr_up + x);
        int32x4_t y_lo = widen_lo(y8);
        int32x4_t y_hi = widen_hi(y8);
        int32x4_t cb_lo = vsubq_s32(widen_lo(cb8), bias);
        int32x4_t cb_hi = vsubq_s32(widen_hi(cb8), bias);
        int32x4_t cr_lo = vsubq_s32(widen_lo(cr8), bias);
        int32x4_t cr_hi = vsubq_s32(widen_hi(cr8), bias);
        int32x4_t r_lo = clip_s32(vaddq_s32(y_lo, vshrq_n_s32(vmlaq_n_s32(half, cr_lo, crr), 16)));
        int32x4_t r_hi = clip_s32(vaddq_s32(y_hi, vshrq_n_s32(vmlaq_n_s32(half, cr_hi, crr), 16)));
        int32x4_t b_lo = clip_s32(vaddq_s32(y_lo, vshrq_n_s32(vmlaq_n_s32(half, cb_lo, cbb), 16)));
        int32x4_t b_hi = clip_s32(vaddq_s32(y_hi, vshrq_n_s32(vmlaq_n_s32(half, cb_hi, cbb), 16)));
        int32x4_t gacc_lo = vmlaq_n_s32(vmlaq_n_s32(half, cb_lo, cbg), cr_lo, crg);
        int32x4_t gacc_hi = vmlaq_n_s32(vmlaq_n_s32(half, cb_hi, cbg), cr_hi, crg);
        int32x4_t g_lo = clip_s32(vaddq_s32(y_lo, vshrq_n_s32(gacc_lo, 16)));
        int32x4_t g_hi = clip_s32(vaddq_s32(y_hi, vshrq_n_s32(gacc_hi, 16)));
        uint8x8x3_t rgb;
        rgb.val[0] = pack_u8(r_lo, r_hi);
        rgb.val[1] = pack_u8(g_lo, g_hi);
        rgb.val[2] = pack_u8(b_lo, b_hi);
        vst3_u8(dst + 3 * x, rgb);
    }
    for (; x < width; x++) {
        int yy = yrow[x];
        int cbi = cb_up[x];
        int cri = cr_up[x];
        dst[3 * x] = clip_u8(yy + g_crr[cri]);
        dst[3 * x + 1] = clip_u8(yy + ((g_cbg[cbi] + g_crg[cri]) >> SCALEBITS));
        dst[3 * x + 2] = clip_u8(yy + g_cbb[cbi]);
    }
}
#endif

static void fancy_h2v1_row(const uint8_t* s, uint8_t* out, int cw) {
    int last = cw - 1;
    int k;
    out[0] = s[0];
    out[1] = (uint8_t)((s[0] * 3 + s[1] + 2) >> 2);
    k = 1;
#ifdef ROUTE2_NEON
    for (; k + 8 <= last; k += 8) {
        uint8x8_t prev = vld1_u8(s + k - 1);
        uint8x8_t cur = vld1_u8(s + k);
        uint8x8_t next = vld1_u8(s + k + 1);
        uint16x8_t prev16 = vmovl_u8(prev);
        uint16x8_t cur16 = vmovl_u8(cur);
        uint16x8_t next16 = vmovl_u8(next);
        uint16x8_t three = vmulq_n_u16(cur16, 3);
        uint16x8_t left = vshrq_n_u16(vaddq_u16(vaddq_u16(three, prev16), vdupq_n_u16(1)), 2);
        uint16x8_t right = vshrq_n_u16(vaddq_u16(vaddq_u16(three, next16), vdupq_n_u16(2)), 2);
        uint8x8x2_t z;
        z.val[0] = vmovn_u16(left);
        z.val[1] = vmovn_u16(right);
        vst2_u8(out + 2 * k, z);
    }
#endif
    for (; k < last; k++) {
        int v = s[k];
        out[2 * k] = (uint8_t)((v * 3 + s[k - 1] + 1) >> 2);
        out[2 * k + 1] = (uint8_t)((v * 3 + s[k + 1] + 2) >> 2);
    }
    out[2 * last] = (uint8_t)((s[last] * 3 + s[last - 1] + 1) >> 2);
    out[2 * last + 1] = s[last];
}

int route2_yuv422_to_rgb(
    const uint8_t* y,
    int y_stride,
    const uint8_t* cb,
    int cb_stride,
    const uint8_t* cr,
    int cr_stride,
    uint8_t* rgb,
    int rgb_stride,
    int width,
    int height) {
    int row;
    int cw;
    uint8_t cb_up[4096];
    uint8_t cr_up[4096];
    if (!y || !cb || !cr || !rgb || width < 4 || width > 4096 || height < 1 || (width & 1)) {
        return 1;
    }
    if (!g_ready) {
        init_tables();
    }
    cw = width >> 1;
    for (row = 0; row < height; row++) {
        const uint8_t* yrow = y + (size_t)row * (size_t)y_stride;
        const uint8_t* cbrow = cb + (size_t)row * (size_t)cb_stride;
        const uint8_t* crrow = cr + (size_t)row * (size_t)cr_stride;
        uint8_t* dst = rgb + (size_t)row * (size_t)rgb_stride;
        int x;
        fancy_h2v1_row(cbrow, cb_up, cw);
        fancy_h2v1_row(crrow, cr_up, cw);
#ifdef ROUTE2_NEON
        color_row_neon(yrow, cb_up, cr_up, dst, width);
        (void)x;
#else
        for (x = 0; x < width; x++) {
            int yy = yrow[x];
            int cbi = cb_up[x];
            int cri = cr_up[x];
            int r = yy + g_crr[cri];
            int g = yy + ((g_cbg[cbi] + g_crg[cri]) >> SCALEBITS);
            int b = yy + g_cbb[cbi];
            dst[3 * x] = clip_u8(r);
            dst[3 * x + 1] = clip_u8(g);
            dst[3 * x + 2] = clip_u8(b);
        }
#endif
    }
    return 0;
}

typedef struct YuvJob {
    const uint8_t* y;
    int y_stride;
    const uint8_t* cb;
    int cb_stride;
    const uint8_t* cr;
    int cr_stride;
    uint8_t* rgb;
    int rgb_stride;
    int width;
    int height;
    int rc;
} YuvJob;

static void* yuv_job(void* arg) {
    YuvJob* job = (YuvJob*)arg;
    job->rc = route2_yuv422_to_rgb(
        job->y, job->y_stride, job->cb, job->cb_stride, job->cr, job->cr_stride,
        job->rgb, job->rgb_stride, job->width, job->height);
    return NULL;
}

int route2_yuv422_to_rgb_pair(
    const uint8_t* y0, int y0_stride, const uint8_t* cb0, int cb0_stride,
    const uint8_t* cr0, int cr0_stride, uint8_t* rgb0, int rgb0_stride,
    const uint8_t* y1, int y1_stride, const uint8_t* cb1, int cb1_stride,
    const uint8_t* cr1, int cr1_stride, uint8_t* rgb1, int rgb1_stride,
    int width, int height) {
    YuvJob right;
    pthread_t thread;
    int left_rc;
    if (!g_ready) {
        init_tables();
    }
    right.y = y1;
    right.y_stride = y1_stride;
    right.cb = cb1;
    right.cb_stride = cb1_stride;
    right.cr = cr1;
    right.cr_stride = cr1_stride;
    right.rgb = rgb1;
    right.rgb_stride = rgb1_stride;
    right.width = width;
    right.height = height;
    right.rc = 1;
    if (pthread_create(&thread, NULL, yuv_job, &right) != 0) {
        left_rc = route2_yuv422_to_rgb(
            y0, y0_stride, cb0, cb0_stride, cr0, cr0_stride, rgb0, rgb0_stride, width, height);
        right.rc = route2_yuv422_to_rgb(
            y1, y1_stride, cb1, cb1_stride, cr1, cr1_stride, rgb1, rgb1_stride, width, height);
        return left_rc || right.rc;
    }
    left_rc = route2_yuv422_to_rgb(
        y0, y0_stride, cb0, cb0_stride, cr0, cr0_stride, rgb0, rgb0_stride, width, height);
    pthread_join(thread, NULL);
    return left_rc || right.rc;
}

/* 取样表只跟几何有关。
 * none：X 只随输出列变，Y 只随输出行变。
 * cw90/ccw90：X 只随输出行变，Y 只随输出列变。
 */
static int g_sample_key_w = -1;
static int g_sample_key_h = -1;
static int g_sample_key_mode = -1;
static int g_sample_key_dst = -1;
static int g_sx[2048];
static int g_sy[2048];
static uint8_t g_sx_ok[2048];
static uint8_t g_sy_ok[2048];
static Route2CpuBox g_box;

static int mode_ok(int mode) {
    return mode == 0 || mode == 1 || mode == 2;
}

static int build_matrix(int eye_w, int eye_h, int mode, int dst, float m[6], int* src_w, int* src_h, int* unpad_w, int* unpad_h, int* pad_left, int* pad_top, double* scale) {
    int up_w = mode == 2 ? eye_w : eye_h;
    int up_h = mode == 2 ? eye_h : eye_w;
    double r;
    int uw;
    int uh;
    int left;
    int top;
    double inv_sx;
    double inv_sy;
    if (!mode_ok(mode) || up_w < 1 || up_h < 1 || dst < 1) {
        return 1;
    }
    r = fmin((double)dst / (double)up_h, (double)dst / (double)up_w);
    uw = (int)nearbyint((double)up_w * r);
    uh = (int)nearbyint((double)up_h * r);
    if (uw < 1 || uh < 1 || uw > dst || uh > dst) {
        return 1;
    }
    left = (int)nearbyint((double)(dst - uw) / 2.0 - 0.1);
    top = (int)nearbyint((double)(dst - uh) / 2.0 - 0.1);
    if (mode == 2) {
        inv_sx = (double)eye_w / (double)uw;
        inv_sy = (double)eye_h / (double)uh;
        m[0] = (float)inv_sx;
        m[1] = 0.f;
        m[2] = (float)(((-left + 0.5) * inv_sx) - 0.5);
        m[3] = 0.f;
        m[4] = (float)inv_sy;
        m[5] = (float)(((-top + 0.5) * inv_sy) - 0.5);
    } else {
        inv_sx = (double)eye_h / (double)uw;
        inv_sy = (double)eye_w / (double)uh;
        if (mode == 0) {
            m[0] = 0.f;
            m[1] = (float)inv_sy;
            m[2] = (float)(((-top + 0.5) * inv_sy) - 0.5);
            m[3] = (float)(-inv_sx);
            m[4] = 0.f;
            m[5] = (float)(((eye_h - 1) + 0.5) + (left - 0.5) * inv_sx);
        } else {
            m[0] = 0.f;
            m[1] = (float)(-inv_sy);
            m[2] = (float)((eye_w - 0.5) + (top - 0.5) * inv_sy);
            m[3] = (float)inv_sx;
            m[4] = 0.f;
            m[5] = (float)(((-left + 0.5) * inv_sx) - 0.5);
        }
    }
    *src_w = up_w;
    *src_h = up_h;
    *unpad_w = uw;
    *unpad_h = uh;
    *pad_left = left;
    *pad_top = top;
    *scale = r;
    return 0;
}

static int prepare_samples(int eye_w, int eye_h, int mode, int dst) {
    float m[6];
    int src_w, src_h, unpad_w, unpad_h, pad_left, pad_top;
    double scale;
    int dx;
    int dy;
    if (eye_w == g_sample_key_w && eye_h == g_sample_key_h && mode == g_sample_key_mode && dst == g_sample_key_dst) {
        return 0;
    }
    if (build_matrix(eye_w, eye_h, mode, dst, m, &src_w, &src_h, &unpad_w, &unpad_h, &pad_left, &pad_top, &scale) != 0) {
        return 1;
    }
    g_box.src_w = src_w;
    g_box.src_h = src_h;
    g_box.dst = dst;
    g_box.unpad_w = unpad_w;
    g_box.unpad_h = unpad_h;
    g_box.pad_left = pad_left;
    g_box.pad_top = pad_top;
    g_box.scale = scale;
    if (mode == 2) {
        if (m[1] != 0.f || m[3] != 0.f) {
            return 1;
        }
        for (dx = 0; dx < dst; dx++) {
            double x = (double)m[0] * (double)dx + (double)m[2];
            int sx = (int)lrint(x);
            g_sx[dx] = sx;
            g_sx_ok[dx] = (fabs(x - (double)sx) <= 1e-5 && sx >= 0 && sx < eye_w) ? 1 : 0;
        }
        for (dy = 0; dy < dst; dy++) {
            double y = (double)m[4] * (double)dy + (double)m[5];
            int sy = (int)lrint(y);
            g_sy[dy] = sy;
            g_sy_ok[dy] = (fabs(y - (double)sy) <= 1e-5 && sy >= 0 && sy < eye_h) ? 1 : 0;
        }
    } else {
        if (m[0] != 0.f || m[4] != 0.f) {
            return 1;
        }
        for (dy = 0; dy < dst; dy++) {
            double x = (double)m[1] * (double)dy + (double)m[2];
            int sx = (int)lrint(x);
            g_sx[dy] = sx;
            g_sx_ok[dy] = (fabs(x - (double)sx) <= 1e-5 && sx >= 0 && sx < eye_w) ? 1 : 0;
        }
        for (dx = 0; dx < dst; dx++) {
            double y = (double)m[3] * (double)dx + (double)m[5];
            int sy = (int)lrint(y);
            g_sy[dx] = sy;
            g_sy_ok[dx] = (fabs(y - (double)sy) <= 1e-5 && sy >= 0 && sy < eye_h) ? 1 : 0;
        }
    }
    g_sample_key_w = eye_w;
    g_sample_key_h = eye_h;
    g_sample_key_mode = mode;
    g_sample_key_dst = dst;
    return 0;
}

typedef struct CpuEyeJob {
    const uint8_t* y;
    int y_pitch;
    const uint8_t* cb;
    int cb_pitch;
    const uint8_t* cr;
    int cr_pitch;
    int x0;
    int c0;
    int cw;
    int dst;
    int mode;
    uint8_t* rgb;
    int rc;
} CpuEyeJob;

static void color_gathered(const uint8_t* yb, const uint8_t* cbb, const uint8_t* crb, uint8_t* packed, int n) {
    int i;
#ifdef ROUTE2_NEON
    color_row_neon(yb, cbb, crb, packed, n);
#else
    for (i = 0; i < n; i++) {
        int yy = yb[i];
        int cbi = cbb[i];
        int cri = crb[i];
        packed[3 * i] = clip_u8(yy + g_crr[cri]);
        packed[3 * i + 1] = clip_u8(yy + ((g_cbg[cbi] + g_crg[cri]) >> SCALEBITS));
        packed[3 * i + 2] = clip_u8(yy + g_cbb[cbi]);
    }
#endif
    (void)i;
}

static void* cpu_eye_job(void* arg) {
    CpuEyeJob* job = (CpuEyeJob*)arg;
    int dst = job->dst;
    int dx;
    int dy;
    uint8_t cb_up[4096];
    uint8_t cr_up[4096];
    uint8_t yb[2048];
    uint8_t cbb[2048];
    uint8_t crb[2048];
    uint8_t packed[2048 * 3];
    int ys[2048];
    memset(job->rgb, 114, (size_t)dst * (size_t)dst * 3);
    if (job->mode == 2) {
        for (dy = 0; dy < dst; dy++) {
            int sy;
            int n;
            int i;
            const uint8_t* yrow;
            const uint8_t* cbrow;
            const uint8_t* crrow;
            if (!g_sy_ok[dy]) {
                continue;
            }
            sy = g_sy[dy];
            yrow = job->y + (size_t)sy * (size_t)job->y_pitch + job->x0;
            cbrow = job->cb + (size_t)sy * (size_t)job->cb_pitch + job->c0;
            crrow = job->cr + (size_t)sy * (size_t)job->cr_pitch + job->c0;
            fancy_h2v1_row(cbrow, cb_up, job->cw);
            fancy_h2v1_row(crrow, cr_up, job->cw);
            n = 0;
            for (dx = 0; dx < dst; dx++) {
                int sx;
                if (!g_sx_ok[dx]) {
                    continue;
                }
                sx = g_sx[dx];
                yb[n] = yrow[sx];
                cbb[n] = cb_up[sx];
                crb[n] = cr_up[sx];
                ys[n] = dx;
                n++;
            }
            color_gathered(yb, cbb, crb, packed, n);
            for (i = 0; i < n; i++) {
                uint8_t* pix = job->rgb + ((size_t)dy * (size_t)dst + (size_t)ys[i]) * 3;
                pix[0] = packed[3 * i];
                pix[1] = packed[3 * i + 1];
                pix[2] = packed[3 * i + 2];
            }
        }
        job->rc = 0;
        return NULL;
    }
    for (dx = 0; dx < dst; dx++) {
        int sy;
        int n;
        int i;
        const uint8_t* yrow;
        const uint8_t* cbrow;
        const uint8_t* crrow;
        if (!g_sy_ok[dx]) {
            continue;
        }
        sy = g_sy[dx];
        yrow = job->y + (size_t)sy * (size_t)job->y_pitch + job->x0;
        cbrow = job->cb + (size_t)sy * (size_t)job->cb_pitch + job->c0;
        crrow = job->cr + (size_t)sy * (size_t)job->cr_pitch + job->c0;
        fancy_h2v1_row(cbrow, cb_up, job->cw);
        fancy_h2v1_row(crrow, cr_up, job->cw);
        n = 0;
        for (dy = 0; dy < dst; dy++) {
            int sx;
            if (!g_sx_ok[dy]) {
                continue;
            }
            sx = g_sx[dy];
            yb[n] = yrow[sx];
            cbb[n] = cb_up[sx];
            crb[n] = cr_up[sx];
            ys[n] = dy;
            n++;
        }
        color_gathered(yb, cbb, crb, packed, n);
        for (i = 0; i < n; i++) {
            uint8_t* pix = job->rgb + ((size_t)ys[i] * (size_t)dst + (size_t)dx) * 3;
            pix[0] = packed[3 * i];
            pix[1] = packed[3 * i + 1];
            pix[2] = packed[3 * i + 2];
        }
    }
    job->rc = 0;
    return NULL;
}

int route2_cpu_letterbox_planes(
    const uint8_t* y,
    int y_pitch,
    const uint8_t* cb,
    int cb_pitch,
    const uint8_t* cr,
    int cr_pitch,
    int full_w,
    int full_h,
    int mode,
    int dst,
    uint8_t* left,
    uint8_t* right,
    Route2CpuBox* info) {
    int eye_w;
    int eye_h;
    CpuEyeJob jobs[2];
    pthread_t thread;
    int spawned;
    int eye;
    if (!y || !cb || !cr || !left || !right || !mode_ok(mode)) {
        return 1;
    }
    if (full_w < 8 || full_h < 2 || (full_w % 4) != 0 || dst < 16 || dst > 2048) {
        return 1;
    }
    if (y_pitch < full_w || cb_pitch < full_w / 2 || cr_pitch < full_w / 2) {
        return 1;
    }
    eye_w = full_w / 2;
    eye_h = full_h;
    if (eye_w > 4096) {
        return 1;
    }
    if (!g_ready) {
        init_tables();
    }
    if (prepare_samples(eye_w, eye_h, mode, dst) != 0) {
        return 1;
    }
    if (info) {
        *info = g_box;
        info->full_w = full_w;
        info->full_h = full_h;
    }
    for (eye = 0; eye < 2; eye++) {
        jobs[eye].y = y;
        jobs[eye].y_pitch = y_pitch;
        jobs[eye].cb = cb;
        jobs[eye].cb_pitch = cb_pitch;
        jobs[eye].cr = cr;
        jobs[eye].cr_pitch = cr_pitch;
        jobs[eye].x0 = eye * eye_w;
        jobs[eye].c0 = eye * (eye_w / 2);
        jobs[eye].cw = eye_w / 2;
        jobs[eye].dst = dst;
        jobs[eye].mode = mode;
        jobs[eye].rgb = eye == 0 ? left : right;
        jobs[eye].rc = 1;
    }
    spawned = pthread_create(&thread, NULL, cpu_eye_job, &jobs[1]) == 0;
    cpu_eye_job(&jobs[0]);
    if (spawned) {
        pthread_join(thread, NULL);
    } else {
        cpu_eye_job(&jobs[1]);
    }
    return jobs[0].rc || jobs[1].rc;
}
