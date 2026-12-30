/* 把解码器的 NVMM 表面映射给 CUDA，不把整幅平面拷回 CPU。 */
#include "nvmm_letterbox.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include <gst/gst.h>

#include <cuda.h>
#include <cudaEGL.h>

#include "nvbufsurface.h"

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
    int cbg);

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
    int cbg);

static int fix_to_int(double x) {
    return (int)(x * 65536.0 + 0.5);
}

static int build_matrix(int eye_w, int eye_h, int mode, int dst, float m[6], Route2NvmmBox* info) {
    int src_w = mode == 2 ? eye_w : eye_h;
    int src_h = mode == 2 ? eye_h : eye_w;
    if ((mode != 0 && mode != 1 && mode != 2) || src_w < 1 || src_h < 1 || dst < 1) {
        return -6;
    }
    double r = std::min((double)dst / (double)src_h, (double)dst / (double)src_w);
    int unpad_w = (int)std::nearbyint(src_w * r);
    int unpad_h = (int)std::nearbyint(src_h * r);
    if (unpad_w < 1 || unpad_h < 1 || unpad_w > dst || unpad_h > dst) {
        return -6;
    }
    int left = (int)std::nearbyint((dst - unpad_w) / 2.0 - 0.1);
    int top = (int)std::nearbyint((dst - unpad_h) / 2.0 - 0.1);
    if (mode == 2) {
        double inv_sx = (double)eye_w / (double)unpad_w;
        double inv_sy = (double)eye_h / (double)unpad_h;
        m[0] = (float)inv_sx;
        m[1] = 0.f;
        m[2] = (float)(((-left + 0.5) * inv_sx) - 0.5);
        m[3] = 0.f;
        m[4] = (float)inv_sy;
        m[5] = (float)(((-top + 0.5) * inv_sy) - 0.5);
    } else {
        double inv_sx = (double)eye_h / (double)unpad_w;
        double inv_sy = (double)eye_w / (double)unpad_h;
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
    if (info) {
        info->src_w = src_w;
        info->src_h = src_h;
        info->dst = dst;
        info->unpad_w = unpad_w;
        info->unpad_h = unpad_h;
        info->pad_left = left;
        info->pad_top = top;
        info->scale = r;
    }
    return 0;
}

int route2_nvmm_letterbox(
    void* gst_buffer,
    int mode,
    int dst,
    uint8_t* left,
    uint8_t* right,
    Route2NvmmBox* info) {
    if (!gst_buffer || !left || !right || (mode != 0 && mode != 1 && mode != 2) || dst < 16 || dst > 2048) {
        return -1;
    }
    cuInit(0);
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
        if (cuDevicePrimaryCtxRetain(&ctx, 0) != CUDA_SUCCESS || cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
            return -3;
        }
    }
    GstMapInfo map;
    std::memset(&map, 0, sizeof(map));
    if (!gst_buffer_map(GST_BUFFER(gst_buffer), &map, GST_MAP_READ) || !map.data) {
        return -5;
    }
    NvBufSurface* src = (NvBufSurface*)map.data;
    int rc = -5;
    int mapped_here = 0;
    CUgraphicsResource resource = nullptr;
    if (src->surfaceList != nullptr && src->surfaceList[0].width > 0 && src->surfaceList[0].planeParams.num_planes == 3) {
        NvBufSurfaceParams* sp = &src->surfaceList[0];
        uint32_t width = sp->width;
        uint32_t height = sp->height;
        int eye_w = (int)(width / 2);
        int eye_h = (int)height;
        if ((width % 4) != 0 || width < 8 || height < 2 || eye_w > 4096) {
            rc = -6;
        } else if (sp->planeParams.bytesPerPix[0] != 1 || sp->planeParams.width[1] * 2 != width || sp->planeParams.width[2] * 2 != width) {
            rc = -6;
        } else {
            float matrix[6];
            rc = build_matrix(eye_w, eye_h, mode, dst, matrix, info);
            if (rc == 0 && info) {
                info->full_w = (int)width;
                info->full_h = (int)height;
            }
            if (rc == 0 && sp->mappedAddr.eglImage == nullptr) {
                if (NvBufSurfaceMapEglImage(src, 0) != 0) {
                    rc = -2;
                } else {
                    mapped_here = 1;
                }
            }
            if (rc == 0) {
                EGLImageKHR image = (EGLImageKHR)sp->mappedAddr.eglImage;
                CUresult status = cuGraphicsEGLRegisterImage(&resource, image, CU_GRAPHICS_MAP_RESOURCE_FLAGS_READ_ONLY);
                if (status != CUDA_SUCCESS) {
                    std::fprintf(stderr, "cuGraphicsEGLRegisterImage failed %d\n", (int)status);
                    rc = -3;
                } else {
                    CUeglFrame frame;
                    std::memset(&frame, 0, sizeof(frame));
                    status = cuGraphicsResourceGetMappedEglFrame(&frame, resource, 0, 0);
                    if (status != CUDA_SUCCESS) {
                        std::fprintf(stderr, "cuGraphicsResourceGetMappedEglFrame failed %d\n", (int)status);
                        rc = -3;
                    } else {
                        cuCtxSynchronize();
                        int crr = fix_to_int(1.40200);
                        int cbb = fix_to_int(1.77200);
                        int crg = -fix_to_int(0.71414);
                        int cbg = -fix_to_int(0.34414);
                        if (frame.frameType == CU_EGL_FRAME_TYPE_PITCH) {
                            if (frame.planeCount < 3 || !frame.frame.pPitch[0] || !frame.frame.pPitch[1] || !frame.frame.pPitch[2]) {
                                rc = -4;
                            } else {
                                int y_pitch = frame.pitch != 0 ? (int)frame.pitch : (int)sp->planeParams.pitch[0];
                                rc = route2_letterbox_pitch(
                                    frame.frame.pPitch[0], frame.frame.pPitch[1], frame.frame.pPitch[2],
                                    y_pitch, (int)sp->planeParams.pitch[1], (int)sp->planeParams.pitch[2],
                                    left, right, eye_w, eye_h, dst, matrix, crr, cbb, crg, cbg);
                            }
                        } else if (frame.frameType == CU_EGL_FRAME_TYPE_ARRAY) {
                            if (frame.planeCount < 3 || !frame.frame.pArray[0] || !frame.frame.pArray[1] || !frame.frame.pArray[2]) {
                                rc = -4;
                            } else {
                                rc = route2_letterbox_array(
                                    frame.frame.pArray[0], frame.frame.pArray[1], frame.frame.pArray[2],
                                    left, right, eye_w, eye_h, dst, matrix, crr, cbb, crg, cbg);
                            }
                        } else {
                            rc = -4;
                        }
                    }
                    cuGraphicsUnregisterResource(resource);
                    resource = nullptr;
                }
            }
        }
    }
    if (mapped_here) {
        NvBufSurfaceUnMapEglImage(src, 0);
    }
    gst_buffer_unmap(GST_BUFFER(gst_buffer), &map);
    return rc;
}
