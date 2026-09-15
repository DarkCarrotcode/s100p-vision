#ifndef CLEANER_HBN_VNODE_FRAME_ADAPTER_H
#define CLEANER_HBN_VNODE_FRAME_ADAPTER_H

#include <stddef.h>
#include <stdint.h>

#include <hbn_vpf_interface.h>

#ifdef __cplusplus
extern "C" {
#endif

struct cleaner_hbn_vnode_source {
    hbn_vnode_handle_t vnode;
    uint32_t output_channel;
    uint32_t timeout_ms;
    const char *role;
    const char *channel_id;
    int hardware_synchronized;
};

struct cleaner_hbn_vnode_ops {
    hobot_status (*getframe)(
        hbn_vnode_handle_t vnode,
        uint32_t output_channel,
        uint32_t timeout_ms,
        hbn_vnode_image_t *image
    );
    hobot_status (*releaseframe)(
        hbn_vnode_handle_t vnode,
        uint32_t output_channel,
        hbn_vnode_image_t *image
    );
};

struct cleaner_hbn_forward_result {
    uint32_t hbn_frame_id;
    uint64_t capture_monotonic_ns;
    size_t payload_bytes;
    int getframe_status;
    int releaseframe_status;
};

/*
 * Acquire and forward exactly one already-normalized NV12 frame. This function
 * does not create/start a vnode, touch a sensor, or own a vflow. Every frame
 * successfully acquired from HBN is released exactly once, including when
 * validation or socket output fails.
 */
int cleaner_hbn_forward_one_vnode_frame(
    int client_fd,
    const struct cleaner_hbn_vnode_source *source,
    const struct cleaner_hbn_vnode_ops *ops,
    uint64_t sequence,
    struct cleaner_hbn_forward_result *result
);

#ifdef __cplusplus
}
#endif

#endif
