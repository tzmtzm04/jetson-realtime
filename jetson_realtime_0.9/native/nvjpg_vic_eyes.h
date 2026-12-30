/* NVJPG 解码一整幅 4:2:2，VIC 最近邻裁出左右眼。不缩放、不旋转。 */
#ifndef ROUTE2_NVJPG_VIC_EYES_H
#define ROUTE2_NVJPG_VIC_EYES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Route2Nvjpg Route2Nvjpg;

/* 0 成功。失败返回负数。 */
int route2_nvjpg_open(Route2Nvjpg** out);
/* 只开 VIC 裁眼，不创建单张 NVJPG 解码器。流式解码由外面的管道持有硬件块。 */
int route2_vic_open(Route2Nvjpg** out);
void route2_nvjpg_close(Route2Nvjpg* ctx);

/*
 * 解一帧 JPEG，裁左右眼，把紧凑平面写入调用方缓冲。
 * Y 容量是 eye_h * eye_w，Cb/Cr 容量是 eye_h * (eye_w / 2)。
 * 宽高必须是偶数，右眼从水平中线切开。
 * 返回 0。缓冲不够返回 2，并仍写出 full_w/full_h。
 */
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
    int* full_h);

/*
 * gst_buffer 是已经解出的 NVMM 4:2:2。按行把左右眼切开，不经过 VIC。
 * 缓冲在函数返回前必须保持有效。
 */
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
    int* full_h);

#ifdef __cplusplus
}
#endif

#endif
