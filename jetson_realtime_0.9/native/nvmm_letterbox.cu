/* GPU 读已经映射好的 4:2:2 平面。fancy upsample 和整数矩阵与 libjpeg 相同。 */
#include "nvmm_letterbox.h"

#include <cstddef>
#include <cstdint>

#include <cuda.h>
#include <cuda_runtime.h>

constexpr int kScaleBits = 16;
constexpr int kOneHalf = 1 << (kScaleBits - 1);

struct PitchSrc {
    const unsigned char* y;
    const unsigned char* cb;
    const unsigned char* cr;
    int y_pitch;
    int cb_pitch;
    int cr_pitch;
};

struct ArraySrc {
    cudaSurfaceObject_t y;
    cudaSurfaceObject_t cb;
    cudaSurfaceObject_t cr;
};

__device__ __forceinline__ unsigned char load_plane(const PitchSrc& src, int plane, int x, int y) {
    const unsigned char* base = plane == 0 ? src.y : plane == 1 ? src.cb : src.cr;
    int pitch = plane == 0 ? src.y_pitch : plane == 1 ? src.cb_pitch : src.cr_pitch;
    return base[(size_t)y * (size_t)pitch + x];
}

__device__ __forceinline__ unsigned char load_plane(const ArraySrc& src, int plane, int x, int y) {
    cudaSurfaceObject_t surf = plane == 0 ? src.y : plane == 1 ? src.cb : src.cr;
    return surf2Dread<unsigned char>(surf, x, y);
}

__device__ __forceinline__ unsigned char clip_u8(int v) {
    if (v < 0) {
        return 0;
    }
    if (v > 255) {
        return 255;
    }
    return (unsigned char)v;
}

template <typename Src>
__device__ int chroma_up(const Src& src, int plane, int c0, int cw, int x, int row) {
    int last = cw - 1;
    int k = x >> 1;
    if (k < 0) {
        k = 0;
    }
    if (k > last) {
        k = last;
    }
    int prev_k = k > 0 ? k - 1 : 0;
    int next_k = k < last ? k + 1 : last;
    int s0 = load_plane(src, plane, c0, row);
    int s1 = cw > 1 ? load_plane(src, plane, c0 + 1, row) : s0;
    int sk = load_plane(src, plane, c0 + k, row);
    int sprev = load_plane(src, plane, c0 + prev_k, row);
    int snext = load_plane(src, plane, c0 + next_k, row);
    int slast = load_plane(src, plane, c0 + last, row);
    int sprevlast = last > 0 ? load_plane(src, plane, c0 + last - 1, row) : slast;
    if (x == 0) {
        return s0;
    }
    if (x == 1) {
        return (s0 * 3 + s1 + 2) >> 2;
    }
    if (x == (last << 1)) {
        return (slast * 3 + sprevlast + 1) >> 2;
    }
    if (x == (last << 1) + 1) {
        return slast;
    }
    if ((x & 1) == 0) {
        return (sk * 3 + sprev + 1) >> 2;
    }
    return (sk * 3 + snext + 2) >> 2;
}

template <typename Src>
__global__ void letterbox_kernel(
    Src src,
    unsigned char* left,
    unsigned char* right,
    int eye_w,
    int eye_h,
    int dst,
    float m0,
    float m1,
    float m2,
    float m3,
    float m4,
    float m5,
    int crr,
    int cbb,
    int crg,
    int cbg) {
    int dx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int dy = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int eye = (int)blockIdx.z;
    if (dx >= dst || dy >= dst || eye > 1) {
        return;
    }
    unsigned char* dst_rgb = eye == 0 ? left : right;
    unsigned char* pix = dst_rgb + ((size_t)dy * (size_t)dst + dx) * 3;
    double X = (double)m0 * (double)dx + (double)m1 * (double)dy + (double)m2;
    double Y = (double)m3 * (double)dx + (double)m4 * (double)dy + (double)m5;
    int sx = (int)lrint(X);
    int sy = (int)lrint(Y);
    if (fabs(X - (double)sx) > 1e-5 || fabs(Y - (double)sy) > 1e-5 || sx < 0 || sy < 0 || sx >= eye_w || sy >= eye_h) {
        pix[0] = 114;
        pix[1] = 114;
        pix[2] = 114;
        return;
    }
    int x0 = eye == 0 ? 0 : eye_w;
    int c0 = eye == 0 ? 0 : (eye_w >> 1);
    int cw = eye_w >> 1;
    int yv = load_plane(src, 0, x0 + sx, sy);
    int cb = chroma_up(src, 1, c0, cw, sx, sy);
    int cr = chroma_up(src, 2, c0, cw, sx, sy);
    int cbx = cb - 128;
    int crx = cr - 128;
    pix[0] = clip_u8(yv + ((crr * crx + kOneHalf) >> kScaleBits));
    pix[1] = clip_u8(yv + ((cbg * cbx + kOneHalf + crg * crx) >> kScaleBits));
    pix[2] = clip_u8(yv + ((cbb * cbx + kOneHalf) >> kScaleBits));
}

static uint8_t* g_device = nullptr;
static size_t g_device_bytes = 0;

static int ensure_device(size_t bytes) {
    if (g_device && g_device_bytes >= bytes) {
        return 0;
    }
    if (g_device) {
        cudaFree(g_device);
        g_device = nullptr;
        g_device_bytes = 0;
    }
    if (cudaMalloc(&g_device, bytes) != cudaSuccess) {
        return -5;
    }
    g_device_bytes = bytes;
    return 0;
}

static int copy_out(unsigned char* d_left, unsigned char* d_right, uint8_t* left, uint8_t* right, size_t bytes) {
    if (cudaMemcpy(left, d_left, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -5;
    }
    if (cudaMemcpy(right, d_right, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -5;
    }
    return 0;
}

extern "C" int route2_letterbox_pitch(
    const void* y,
    const void* cb,
    const void* cr,
    int y_pitch,
    int cb_pitch,
    int cr_pitch,
    uint8_t* left,
    uint8_t* right,
    int eye_w,
    int eye_h,
    int dst,
    const float* matrix,
    int crr,
    int cbb,
    int crg,
    int cbg) {
    size_t bytes = (size_t)dst * (size_t)dst * 3;
    if (ensure_device(bytes * 2) != 0) {
        return -5;
    }
    PitchSrc src;
    src.y = (const unsigned char*)y;
    src.cb = (const unsigned char*)cb;
    src.cr = (const unsigned char*)cr;
    src.y_pitch = y_pitch;
    src.cb_pitch = cb_pitch;
    src.cr_pitch = cr_pitch;
    unsigned char* d_left = g_device;
    unsigned char* d_right = g_device + bytes;
    dim3 block(16, 16);
    dim3 grid((dst + 15) / 16, (dst + 15) / 16, 2);
    letterbox_kernel<PitchSrc><<<grid, block>>>(
        src, d_left, d_right, eye_w, eye_h, dst,
        matrix[0], matrix[1], matrix[2], matrix[3], matrix[4], matrix[5],
        crr, cbb, crg, cbg);
    if (cudaGetLastError() != cudaSuccess) {
        return -5;
    }
    return copy_out(d_left, d_right, left, right, bytes);
}

extern "C" int route2_letterbox_array(
    CUarray y,
    CUarray cb,
    CUarray cr,
    uint8_t* left,
    uint8_t* right,
    int eye_w,
    int eye_h,
    int dst,
    const float* matrix,
    int crr,
    int cbb,
    int crg,
    int cbg) {
    size_t bytes = (size_t)dst * (size_t)dst * 3;
    if (ensure_device(bytes * 2) != 0) {
        return -5;
    }
    cudaResourceDesc rd[3];
    cudaSurfaceObject_t surf[3] = {0, 0, 0};
    CUarray arrays[3] = {y, cb, cr};
    for (int i = 0; i < 3; i++) {
        rd[i] = {};
        rd[i].resType = cudaResourceTypeArray;
        rd[i].res.array.array = (cudaArray_t)arrays[i];
        if (cudaCreateSurfaceObject(&surf[i], &rd[i]) != cudaSuccess) {
            for (int j = 0; j < i; j++) {
                cudaDestroySurfaceObject(surf[j]);
            }
            return -4;
        }
    }
    ArraySrc src;
    src.y = surf[0];
    src.cb = surf[1];
    src.cr = surf[2];
    unsigned char* d_left = g_device;
    unsigned char* d_right = g_device + bytes;
    dim3 block(16, 16);
    dim3 grid((dst + 15) / 16, (dst + 15) / 16, 2);
    letterbox_kernel<ArraySrc><<<grid, block>>>(
        src, d_left, d_right, eye_w, eye_h, dst,
        matrix[0], matrix[1], matrix[2], matrix[3], matrix[4], matrix[5],
        crr, cbb, crg, cbg);
    cudaError_t err = cudaGetLastError();
    int rc = err == cudaSuccess ? copy_out(d_left, d_right, left, right, bytes) : -5;
    for (int i = 0; i < 3; i++) {
        cudaDestroySurfaceObject(surf[i]);
    }
    return rc;
}
