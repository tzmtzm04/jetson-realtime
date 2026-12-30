/* 把解码器的 NVMM 表面映给 CPU，就地读，不把整幅平面拷出来。 */
#include "nvmm_cpu_letterbox.h"

#include <cstring>

#include <gst/gst.h>

#include "nvbufsurface.h"

static int map_plane(NvBufSurface* surf, int plane, const uint8_t** addr, int* pitch) {
    if (NvBufSurfaceMap(surf, 0, plane, NVBUF_MAP_READ) != 0) {
        return -2;
    }
    if (NvBufSurfaceSyncForCpu(surf, 0, plane) != 0) {
        NvBufSurfaceUnMap(surf, 0, plane);
        return -2;
    }
    NvBufSurfaceParams* p = &surf->surfaceList[0];
    if (p->mappedAddr.addr[plane] == nullptr || p->planeParams.pitch[plane] == 0) {
        NvBufSurfaceUnMap(surf, 0, plane);
        return -2;
    }
    *addr = (const uint8_t*)p->mappedAddr.addr[plane];
    *pitch = (int)p->planeParams.pitch[plane];
    return 0;
}

int route2_nvmm_cpu_letterbox(
    void* gst_buffer,
    int mode,
    int dst,
    uint8_t* left,
    uint8_t* right,
    Route2CpuBox* info) {
    if (!gst_buffer || !left || !right || (mode != 0 && mode != 1 && mode != 2) || dst < 16 || dst > 2048) {
        return -1;
    }
    GstMapInfo map;
    std::memset(&map, 0, sizeof(map));
    if (!gst_buffer_map(GST_BUFFER(gst_buffer), &map, GST_MAP_READ) || !map.data) {
        return -5;
    }
    NvBufSurface* src = (NvBufSurface*)map.data;
    int rc = -5;
    int mapped[3] = {0, 0, 0};
    const uint8_t* addr[3] = {nullptr, nullptr, nullptr};
    int pitch[3] = {0, 0, 0};
    if (src->surfaceList != nullptr && src->surfaceList[0].width > 0 &&
        src->surfaceList[0].planeParams.num_planes == 3) {
        NvBufSurfaceParams* sp = &src->surfaceList[0];
        int width = (int)sp->width;
        int height = (int)sp->height;
        if (sp->planeParams.bytesPerPix[0] != 1 || sp->planeParams.width[1] * 2 != (uint32_t)width ||
            sp->planeParams.width[2] * 2 != (uint32_t)width) {
            rc = -6;
        } else {
            rc = 0;
            for (int plane = 0; plane < 3 && rc == 0; plane++) {
                rc = map_plane(src, plane, &addr[plane], &pitch[plane]);
                if (rc == 0) {
                    mapped[plane] = 1;
                }
            }
            if (rc == 0) {
                int step = route2_cpu_letterbox_planes(
                    addr[0], pitch[0], addr[1], pitch[1], addr[2], pitch[2],
                    width, height, mode, dst, left, right, info);
                rc = step == 0 ? 0 : -6;
            }
        }
    }
    for (int plane = 0; plane < 3; plane++) {
        if (mapped[plane]) {
            NvBufSurfaceUnMap(src, 0, plane);
        }
    }
    gst_buffer_unmap(GST_BUFFER(gst_buffer), &map);
    return rc;
}
