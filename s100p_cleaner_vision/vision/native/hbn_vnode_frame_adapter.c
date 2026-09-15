#include "hbn_vnode_frame_adapter.h"

#include "hbn_frame_writer.h"

#include <errno.h>
#include <limits.h>
#include <string.h>

static int validate_source(
    int client_fd,
    const struct cleaner_hbn_vnode_source *source,
    const struct cleaner_hbn_vnode_ops *ops
) {
    if (client_fd < 0 || source == NULL || ops == NULL ||
        ops->getframe == NULL || ops->releaseframe == NULL ||
        source->timeout_ms == 0u || source->timeout_ms > 60000u ||
        source->role == NULL || source->channel_id == NULL ||
        (source->hardware_synchronized != 0 &&
         source->hardware_synchronized != 1)) {
        errno = EINVAL;
        return -1;
    }
    return 0;
}

static int validate_nv12(
    const hbn_vnode_image_t *image,
    size_t *plane_y_bytes,
    size_t *plane_uv_bytes
) {
    const hb_mem_graphic_buf_t *buffer;
    uint64_t y_bytes;
    uint64_t uv_bytes;

    if (image == NULL || plane_y_bytes == NULL || plane_uv_bytes == NULL) {
        errno = EINVAL;
        return -1;
    }
    buffer = &image->buffer;
    if (buffer->format != MEM_PIX_FMT_NV12 || buffer->plane_cnt != 2 ||
        buffer->width < 2 || buffer->height < 2 || buffer->width > 8192 ||
        buffer->height > 8192 || (buffer->width & 1) != 0 ||
        (buffer->height & 1) != 0 || buffer->stride < buffer->width ||
        buffer->vstride < buffer->height || buffer->virt_addr[0] == NULL ||
        buffer->virt_addr[1] == NULL || image->info.timestamps == 0u) {
        errno = EPROTO;
        return -1;
    }
    y_bytes = (uint64_t)(uint32_t)buffer->stride * (uint32_t)buffer->height;
    uv_bytes = (uint64_t)(uint32_t)buffer->stride *
               ((uint32_t)buffer->height / 2u);
    if (y_bytes > SIZE_MAX || uv_bytes > SIZE_MAX ||
        y_bytes + uv_bytes > CLEANER_HBN_MAX_FRAME_BYTES ||
        buffer->size[0] < y_bytes || buffer->size[1] < uv_bytes) {
        errno = EMSGSIZE;
        return -1;
    }
    *plane_y_bytes = (size_t)y_bytes;
    *plane_uv_bytes = (size_t)uv_bytes;
    return 0;
}

int cleaner_hbn_forward_one_vnode_frame(
    int client_fd,
    const struct cleaner_hbn_vnode_source *source,
    const struct cleaner_hbn_vnode_ops *ops,
    uint64_t sequence,
    struct cleaner_hbn_forward_result *result
) {
    hbn_vnode_image_t image;
    struct cleaner_hbn_frame_header header;
    size_t plane_y_bytes = 0u;
    size_t plane_uv_bytes = 0u;
    int operation_errno = 0;
    int write_status = -1;
    int release_status;
    hobot_status get_status;

    if (validate_source(client_fd, source, ops) != 0 || result == NULL) {
        errno = EINVAL;
        return -1;
    }
    memset(result, 0, sizeof(*result));
    memset(&image, 0, sizeof(image));
    get_status = ops->getframe(
        source->vnode,
        source->output_channel,
        source->timeout_ms,
        &image
    );
    result->getframe_status = (int)get_status;
    if (get_status != 0) {
        errno = EIO;
        return -1;
    }

    result->hbn_frame_id = image.info.frame_id;
    result->capture_monotonic_ns = image.info.timestamps;
    if (validate_nv12(&image, &plane_y_bytes, &plane_uv_bytes) == 0) {
        memset(&header, 0, sizeof(header));
        header.role = source->role;
        header.channel_id = source->channel_id;
        header.sequence = sequence;
        header.capture_monotonic_ns = image.info.timestamps;
        header.timestamp_source = "vin_hardware";
        header.hardware_synchronized = source->hardware_synchronized;
        header.width = (uint32_t)image.buffer.width;
        header.height = (uint32_t)image.buffer.height;
        header.stride_y = (uint32_t)image.buffer.stride;
        header.stride_uv = (uint32_t)image.buffer.stride;
        result->payload_bytes = plane_y_bytes + plane_uv_bytes;
        write_status = cleaner_hbn_write_nv12_planes(
            client_fd,
            &header,
            image.buffer.virt_addr[0],
            plane_y_bytes,
            image.buffer.virt_addr[1],
            plane_uv_bytes
        );
    }
    operation_errno = errno;
    release_status = ops->releaseframe(
        source->vnode,
        source->output_channel,
        &image
    );
    result->releaseframe_status = release_status;
    if (write_status != 0) {
        errno = operation_errno != 0 ? operation_errno : EIO;
        return -1;
    }
    if (release_status != 0) {
        errno = EIO;
        return -1;
    }
    return 0;
}
