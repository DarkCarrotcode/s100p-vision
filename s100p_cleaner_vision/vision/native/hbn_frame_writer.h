#ifndef CLEANER_HBN_FRAME_WRITER_H
#define CLEANER_HBN_FRAME_WRITER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CLEANER_HBN_MAX_FRAME_BYTES (32u * 1024u * 1024u)

struct cleaner_hbn_frame_header {
    const char *role;
    const char *channel_id;
    uint64_t sequence;
    uint64_t capture_monotonic_ns;
    const char *timestamp_source;
    int hardware_synchronized;
    uint32_t width;
    uint32_t height;
    uint32_t stride_y;
    uint32_t stride_uv;
};

/*
 * Write one cleaner.hbn-nv12-frame/1.0 record to an already connected Unix
 * stream fd. Returns 0 on success and -1 with errno set on validation or I/O
 * failure. This API carries frames only; it has no map or motion fields.
 */
int cleaner_hbn_write_nv12_frame(
    int fd,
    const struct cleaner_hbn_frame_header *header,
    const uint8_t *payload,
    size_t payload_bytes
);

/*
 * Write NV12 held in separate HBN Y and UV planes without joining them into a
 * temporary allocation. Plane byte counts cover active height including
 * horizontal stride padding, not any allocator-only vertical padding.
 */
int cleaner_hbn_write_nv12_planes(
    int fd,
    const struct cleaner_hbn_frame_header *header,
    const uint8_t *plane_y,
    size_t plane_y_bytes,
    const uint8_t *plane_uv,
    size_t plane_uv_bytes
);

#ifdef __cplusplus
}
#endif

#endif
