#include "hbn_vnode_frame_adapter.h"

#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static uint8_t plane_y[12] = {
    16u, 32u, 48u, 64u, 1u, 2u,
    80u, 96u, 112u, 128u, 3u, 4u
};
static uint8_t plane_uv[6] = {128u, 128u, 128u, 128u, 5u, 6u};
static int fake_get_status;
static int fake_release_status;
static int fake_get_calls;
static int fake_release_calls;
static int fake_format;
static uint64_t fake_timestamp;
static uint64_t fake_y_size;
static uint64_t fake_uv_size;

static hobot_status fake_getframe(
    hbn_vnode_handle_t vnode,
    uint32_t output_channel,
    uint32_t timeout_ms,
    hbn_vnode_image_t *image
) {
    (void)vnode;
    (void)output_channel;
    assert(timeout_ms == 25u);
    ++fake_get_calls;
    if (fake_get_status != 0) {
        return fake_get_status;
    }
    memset(image, 0, sizeof(*image));
    image->info.frame_id = 77u;
    image->info.timestamps = fake_timestamp;
    image->buffer.format = fake_format;
    image->buffer.plane_cnt = 2;
    image->buffer.width = 4;
    image->buffer.height = 2;
    image->buffer.stride = 6;
    image->buffer.vstride = 2;
    image->buffer.size[0] = fake_y_size;
    image->buffer.size[1] = fake_uv_size;
    image->buffer.virt_addr[0] = plane_y;
    image->buffer.virt_addr[1] = plane_uv;
    return 0;
}

static hobot_status fake_releaseframe(
    hbn_vnode_handle_t vnode,
    uint32_t output_channel,
    hbn_vnode_image_t *image
) {
    (void)vnode;
    (void)output_channel;
    assert(image->info.frame_id == 77u);
    ++fake_release_calls;
    return fake_release_status;
}

static void reset_fake(void) {
    fake_get_status = 0;
    fake_release_status = 0;
    fake_get_calls = 0;
    fake_release_calls = 0;
    fake_format = MEM_PIX_FMT_NV12;
    fake_timestamp = 1234567890u;
    fake_y_size = sizeof(plane_y);
    fake_uv_size = sizeof(plane_uv);
}

static struct cleaner_hbn_vnode_source source(void) {
    struct cleaner_hbn_vnode_source value;
    memset(&value, 0, sizeof(value));
    value.vnode = (hbn_vnode_handle_t)5;
    value.output_channel = 0u;
    value.timeout_ms = 25u;
    value.role = "front";
    value.channel_id = "j2100-a";
    value.hardware_synchronized = 0;
    return value;
}

static struct cleaner_hbn_vnode_ops operations(void) {
    struct cleaner_hbn_vnode_ops value;
    value.getframe = fake_getframe;
    value.releaseframe = fake_releaseframe;
    return value;
}

int main(void) {
    struct cleaner_hbn_vnode_source config = source();
    struct cleaner_hbn_vnode_ops ops = operations();
    struct cleaner_hbn_forward_result result;
    uint8_t record[2048];
    int sockets[2];
    ssize_t bytes;

    reset_fake();
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    assert(cleaner_hbn_forward_one_vnode_frame(
        sockets[0], &config, &ops, 9u, &result
    ) == 0);
    assert(fake_get_calls == 1 && fake_release_calls == 1);
    assert(result.hbn_frame_id == 77u);
    assert(result.capture_monotonic_ns == fake_timestamp);
    assert(result.payload_bytes == sizeof(plane_y) + sizeof(plane_uv));
    bytes = recv(sockets[1], record, sizeof(record), 0);
    assert(bytes > (ssize_t)(sizeof(plane_y) + sizeof(plane_uv)));
    assert(memcmp(record + bytes - (ssize_t)sizeof(plane_uv), plane_uv, sizeof(plane_uv)) == 0);
    assert(memcmp(
        record + bytes - (ssize_t)sizeof(plane_uv) - (ssize_t)sizeof(plane_y),
        plane_y,
        sizeof(plane_y)
    ) == 0);
    close(sockets[0]);
    close(sockets[1]);

    reset_fake();
    fake_format = MEM_PIX_FMT_RAW12;
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    assert(cleaner_hbn_forward_one_vnode_frame(
        sockets[0], &config, &ops, 10u, &result
    ) == -1);
    assert(errno == EPROTO);
    assert(fake_release_calls == 1);
    close(sockets[0]);
    close(sockets[1]);

    reset_fake();
    fake_y_size = sizeof(plane_y) - 1u;
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    assert(cleaner_hbn_forward_one_vnode_frame(
        sockets[0], &config, &ops, 11u, &result
    ) == -1);
    assert(errno == EMSGSIZE);
    assert(fake_release_calls == 1);
    close(sockets[0]);
    close(sockets[1]);

    reset_fake();
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    close(sockets[1]);
    assert(cleaner_hbn_forward_one_vnode_frame(
        sockets[0], &config, &ops, 12u, &result
    ) == -1);
    assert(errno == EPIPE);
    assert(fake_release_calls == 1);
    close(sockets[0]);

    reset_fake();
    fake_release_status = -99;
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    assert(cleaner_hbn_forward_one_vnode_frame(
        sockets[0], &config, &ops, 13u, &result
    ) == -1);
    assert(errno == EIO);
    assert(fake_release_calls == 1 && result.releaseframe_status == -99);
    close(sockets[0]);
    close(sockets[1]);

    reset_fake();
    fake_get_status = -88;
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    assert(cleaner_hbn_forward_one_vnode_frame(
        sockets[0], &config, &ops, 14u, &result
    ) == -1);
    assert(errno == EIO);
    assert(fake_get_calls == 1 && fake_release_calls == 0);
    close(sockets[0]);
    close(sockets[1]);
    return 0;
}
