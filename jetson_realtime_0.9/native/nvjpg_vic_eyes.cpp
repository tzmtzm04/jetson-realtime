// NVJPG 解出平面 4:2:2，VIC 最近邻把左右眼裁开。不缩放、不旋转。
#include "nvjpg_vic_eyes.h"

#include <string.h>

#include <gst/gst.h>

#include "NvBufSurface.h"
#include "NvJpegDecoder.h"

struct Route2Nvjpg {
    NvJPEGDecoder* dec;
    int left_fd;
    int right_fd;
    uint32_t eye_w;
    uint32_t eye_h;
    NvBufSurfaceColorFormat fmt;
    int session_ready;
};

static int copy_tight(NvBufSurface* surf, int plane, uint8_t* dst, int cap) {
    if (NvBufSurfaceMap(surf, 0, plane, NVBUF_MAP_READ) != 0) {
        return -1;
    }
    if (NvBufSurfaceSyncForCpu(surf, 0, plane) != 0) {
        NvBufSurfaceUnMap(surf, 0, plane);
        return -1;
    }
    NvBufSurfaceParams* p = &surf->surfaceList[0];
    uint32_t h = p->planeParams.height[plane];
    uint32_t row = p->planeParams.width[plane] * p->planeParams.bytesPerPix[plane];
    uint32_t pitch = p->planeParams.pitch[plane];
    if (row == 0 || h == 0 || (int)(h * row) > cap) {
        NvBufSurfaceUnMap(surf, 0, plane);
        return -2;
    }
    uint8_t* addr = (uint8_t*)p->mappedAddr.addr[plane];
    for (uint32_t r = 0; r < h; r++) {
        memcpy(dst + (size_t)r * row, addr + (size_t)r * pitch, row);
    }
    NvBufSurfaceUnMap(surf, 0, plane);
    return (int)(h * row);
}

static int ensure_crop(
    Route2Nvjpg* ctx, uint32_t eye_w, uint32_t eye_h, NvBufSurfaceColorFormat fmt) {
    if (ctx->left_fd >= 0 && ctx->eye_w == eye_w && ctx->eye_h == eye_h && ctx->fmt == fmt) {
        return 0;
    }
    if (ctx->left_fd >= 0) {
        NvBufSurf::NvDestroy(ctx->left_fd);
        ctx->left_fd = -1;
    }
    if (ctx->right_fd >= 0) {
        NvBufSurf::NvDestroy(ctx->right_fd);
        ctx->right_fd = -1;
    }
    NvBufSurf::NvCommonAllocateParams params;
    memset(&params, 0, sizeof(params));
    params.memType = NVBUF_MEM_SURFACE_ARRAY;
    params.width = eye_w;
    params.height = eye_h;
    params.layout = NVBUF_LAYOUT_PITCH;
    params.colorFormat = fmt;
    params.memtag = NvBufSurfaceTag_VIDEO_CONVERT;
    if (NvBufSurf::NvAllocate(&params, 1, &ctx->left_fd) != 0) {
        ctx->left_fd = -1;
        return -1;
    }
    if (NvBufSurf::NvAllocate(&params, 1, &ctx->right_fd) != 0) {
        NvBufSurf::NvDestroy(ctx->left_fd);
        ctx->left_fd = -1;
        ctx->right_fd = -1;
        return -1;
    }
    ctx->eye_w = eye_w;
    ctx->eye_h = eye_h;
    ctx->fmt = fmt;
    return 0;
}

static int crop_eye(int src_fd, int dst_fd, uint32_t src_left, uint32_t eye_w, uint32_t eye_h) {
    NvBufSurf::NvCommonTransformParams tr;
    memset(&tr, 0, sizeof(tr));
    tr.src_top = 0;
    tr.src_left = src_left;
    tr.src_width = eye_w;
    tr.src_height = eye_h;
    tr.dst_top = 0;
    tr.dst_left = 0;
    tr.dst_width = eye_w;
    tr.dst_height = eye_h;
    tr.flag = (NvBufSurfTransform_Transform_Flag)(
        NVBUFSURF_TRANSFORM_CROP_SRC | NVBUFSURF_TRANSFORM_CROP_DST |
        NVBUFSURF_TRANSFORM_FILTER);
    tr.flip = NvBufSurfTransform_None;
    tr.filter = NvBufSurfTransformInter_Nearest;
    return NvBufSurf::NvTransform(&tr, src_fd, dst_fd);
}

static int open_vic(Route2Nvjpg** out, int with_decoder) {
    if (!out) {
        return -1;
    }
    Route2Nvjpg* ctx = new Route2Nvjpg();
    memset(ctx, 0, sizeof(*ctx));
    ctx->left_fd = -1;
    ctx->right_fd = -1;
    ctx->dec = nullptr;
    if (with_decoder) {
        ctx->dec = NvJPEGDecoder::createJPEGDecoder("route2-nvjpg");
        if (!ctx->dec) {
            delete ctx;
            return -2;
        }
    }
    NvBufSurfTransformConfigParams cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.compute_mode = NvBufSurfTransformCompute_VIC;
    cfg.gpu_id = 0;
    cfg.cuda_stream = nullptr;
    if (NvBufSurfTransformSetSessionParams(&cfg) != NvBufSurfTransformError_Success) {
        delete ctx->dec;
        delete ctx;
        return -3;
    }
    ctx->session_ready = 1;
    *out = ctx;
    return 0;
}

int route2_nvjpg_open(Route2Nvjpg** out) {
    return open_vic(out, 1);
}

int route2_vic_open(Route2Nvjpg** out) {
    return open_vic(out, 0);
}

void route2_nvjpg_close(Route2Nvjpg* ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->left_fd >= 0) {
        NvBufSurf::NvDestroy(ctx->left_fd);
    }
    if (ctx->right_fd >= 0) {
        NvBufSurf::NvDestroy(ctx->right_fd);
    }
    delete ctx->dec;
    delete ctx;
}

static int crop_fd(
    Route2Nvjpg* ctx,
    int src_fd,
    NvBufSurface* src,
    uint32_t width,
    uint32_t height,
    uint8_t* left_y,
    uint8_t* left_cb,
    uint8_t* left_cr,
    uint8_t* right_y,
    uint8_t* right_cb,
    uint8_t* right_cr,
    int y_cap,
    int c_cap) {
    if (!src || src_fd < 0) {
        return -5;
    }
    NvBufSurfaceParams* sp = &src->surfaceList[0];
    if (sp->planeParams.num_planes != 3) {
        return -6;
    }
    uint32_t eye_w = width / 2;
    uint32_t eye_h = height;
    if ((width % 2) != 0 || eye_w == 0 || eye_h == 0) {
        return -6;
    }
    if (sp->planeParams.height[0] < eye_h || sp->planeParams.width[0] < width) {
        return -6;
    }
    if (ensure_crop(ctx, eye_w, eye_h, sp->colorFormat) != 0) {
        return -7;
    }
    if (crop_eye(src_fd, ctx->left_fd, 0, eye_w, eye_h) != 0) {
        return -8;
    }
    if (crop_eye(src_fd, ctx->right_fd, eye_w, eye_w, eye_h) != 0) {
        return -8;
    }
    NvBufSurface* eyes[2] = {nullptr, nullptr};
    int fds[2] = {ctx->left_fd, ctx->right_fd};
    uint8_t* ys[2] = {left_y, right_y};
    uint8_t* cbs[2] = {left_cb, right_cb};
    uint8_t* crs[2] = {left_cr, right_cr};
    for (int i = 0; i < 2; i++) {
        if (NvBufSurfaceFromFd(fds[i], (void**)&eyes[i]) != 0 || !eyes[i]) {
            return -5;
        }
        NvBufSurfaceParams* dp = &eyes[i]->surfaceList[0];
        if (dp->planeParams.num_planes != 3) {
            return -6;
        }
        if (dp->planeParams.width[0] != eye_w || dp->planeParams.height[0] != eye_h) {
            return -6;
        }
        if (dp->planeParams.width[1] * 2 != eye_w || dp->planeParams.height[1] != eye_h) {
            return -6;
        }
        if (dp->planeParams.width[2] * 2 != eye_w || dp->planeParams.height[2] != eye_h) {
            return -6;
        }
        int y_bytes = (int)(eye_h * eye_w);
        int c_bytes = (int)(eye_h * (eye_w / 2));
        if (y_cap < y_bytes || c_cap < c_bytes) {
            return 2;
        }
        if (copy_tight(eyes[i], 0, ys[i], y_cap) != y_bytes) {
            return -9;
        }
        if (copy_tight(eyes[i], 1, cbs[i], c_cap) != c_bytes) {
            return -9;
        }
        if (copy_tight(eyes[i], 2, crs[i], c_cap) != c_bytes) {
            return -9;
        }
    }
    return 0;
}

int route2_nvjpg_crop_eyes(
    Route2Nvjpg* ctx,
    const uint8_t* jpeg,
    size_t jpeg_size,
    uint8_t* left_y,
    uint8_t* left_cb,
    uint8_t* left_cr,
    uint8_t* right_y,
    uint8_t* right_cb,
    uint8_t* right_cr,
    int y_cap,
    int c_cap,
    int* full_w,
    int* full_h) {
    if (!ctx || !ctx->dec || !jpeg || jpeg_size == 0) {
        return -1;
    }
    int src_fd = -1;
    uint32_t pixfmt = 0, width = 0, height = 0;
    int ret = ctx->dec->decodeToFd(
        src_fd, const_cast<unsigned char*>(jpeg), jpeg_size, pixfmt, width, height);
    if (ret < 0 || src_fd < 0 || width < 2 || height < 2 || (width % 2) != 0) {
        return -4;
    }
    if (full_w) {
        *full_w = (int)width;
    }
    if (full_h) {
        *full_h = (int)height;
    }
    NvBufSurface* src = nullptr;
    if (NvBufSurfaceFromFd(src_fd, (void**)&src) != 0 || !src) {
        return -5;
    }
    return crop_fd(
        ctx, src_fd, src, width, height,
        left_y, left_cb, left_cr, right_y, right_cb, right_cr, y_cap, c_cap);
}

static int split_plane(
    NvBufSurface* surf,
    int plane,
    uint32_t expect_w,
    uint32_t expect_h,
    uint8_t* left,
    uint8_t* right,
    int cap) {
    if (NvBufSurfaceMap(surf, 0, plane, NVBUF_MAP_READ) != 0) {
        return -1;
    }
    if (NvBufSurfaceSyncForCpu(surf, 0, plane) != 0) {
        NvBufSurfaceUnMap(surf, 0, plane);
        return -1;
    }
    NvBufSurfaceParams* p = &surf->surfaceList[0];
    uint32_t h = p->planeParams.height[plane];
    uint32_t bpp = p->planeParams.bytesPerPix[plane];
    uint32_t w_bytes = p->planeParams.width[plane] * bpp;
    uint32_t pitch = p->planeParams.pitch[plane];
    uint32_t half = expect_w / 2;
    int rc = 0;
    if (bpp != 1 || h != expect_h || w_bytes != expect_w || (expect_w % 2) != 0 || pitch < expect_w) {
        rc = -6;
    } else if ((int)(h * half) > cap) {
        rc = 2;
    } else {
        uint8_t* addr = (uint8_t*)p->mappedAddr.addr[plane];
        for (uint32_t r = 0; r < h; r++) {
            uint8_t* row = addr + (size_t)r * pitch;
            memcpy(left + (size_t)r * half, row, half);
            memcpy(right + (size_t)r * half, row + half, half);
        }
    }
    NvBufSurfaceUnMap(surf, 0, plane);
    return rc;
}

int route2_vic_crop_gst_buffer(
    Route2Nvjpg* ctx,
    void* gst_buffer,
    uint8_t* left_y,
    uint8_t* left_cb,
    uint8_t* left_cr,
    uint8_t* right_y,
    uint8_t* right_cb,
    uint8_t* right_cr,
    int y_cap,
    int c_cap,
    int* full_w,
    int* full_h) {
    if (!ctx || !gst_buffer) {
        return -1;
    }
    GstMapInfo map;
    memset(&map, 0, sizeof(map));
    if (!gst_buffer_map(GST_BUFFER(gst_buffer), &map, GST_MAP_READ) || !map.data) {
        return -5;
    }
    NvBufSurface* src = (NvBufSurface*)map.data;
    int rc = -5;
    if (src->surfaceList != nullptr && src->surfaceList[0].width > 0 &&
        src->surfaceList[0].planeParams.num_planes == 3) {
        NvBufSurfaceParams* sp = &src->surfaceList[0];
        uint32_t width = sp->width;
        uint32_t height = sp->height;
        if (full_w) {
            *full_w = (int)width;
        }
        if (full_h) {
            *full_h = (int)height;
        }
        if ((width % 2) != 0 || width < 2 || height < 1) {
            rc = -6;
        } else if (
            split_plane(src, 0, width, height, left_y, right_y, y_cap) != 0 ||
            split_plane(src, 1, width / 2, height, left_cb, right_cb, c_cap) != 0 ||
            split_plane(src, 2, width / 2, height, left_cr, right_cr, c_cap) != 0) {
            rc = -9;
        } else {
            rc = 0;
        }
    }
    gst_buffer_unmap(GST_BUFFER(gst_buffer), &map);
    return rc;
}
