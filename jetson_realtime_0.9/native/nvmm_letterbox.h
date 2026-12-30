/* 流式 NVMM 4:2:2 直接由 GPU 读，按 libjpeg 公式写出左右眼 640。 */
#ifndef ROUTE2_NVMM_LETTERBOX_H
#define ROUTE2_NVMM_LETTERBOX_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Route2NvmmBox {
    int full_w;
    int full_h;
    int src_w;
    int src_h;
    int dst;
    int unpad_w;
    int unpad_h;
    int pad_left;
    int pad_top;
    double scale;
} Route2NvmmBox;

/*
 * gst_buffer 是 nvv4l2decoder 的 NVMM 4:2:2。函数返回前缓冲必须保持有效。
 * mode：0 是 cw90，1 是 ccw90，2 是 none。left/right 各是 dst*dst*3 的紧凑 RGB。
 * 返回 0。失败返回负数。
 */
int route2_nvmm_letterbox(
    void* gst_buffer,
    int mode,
    int dst,
    uint8_t* left,
    uint8_t* right,
    Route2NvmmBox* info);

#ifdef __cplusplus
}
#endif

#endif
