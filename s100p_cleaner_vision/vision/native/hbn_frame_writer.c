#include "hbn_frame_writer.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define HEADER_BUFFER_BYTES 1024u

static int safe_token(const char *value, size_t maximum) {
    size_t index;
    size_t length;
    if (value == NULL) {
        return 0;
    }
    length = strlen(value);
    if (length == 0u || length > maximum) {
        return 0;
    }
    for (index = 0u; index < length; ++index) {
        const char ch = value[index];
        if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
              (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.')) {
            return 0;
        }
    }
    return 1;
}

static int valid_role(const char *role) {
    return role != NULL &&
           (strcmp(role, "front_left") == 0 || strcmp(role, "front") == 0 ||
            strcmp(role, "front_right") == 0);
}

static int valid_timestamp_source(const char *source) {
    return source != NULL &&
           (strcmp(source, "host_monotonic") == 0 ||
            strcmp(source, "vin_hardware") == 0);
}

static int write_all(int fd, const uint8_t *data, size_t bytes) {
    size_t offset = 0u;
    while (offset < bytes) {
        ssize_t written = send(fd, data + offset, bytes - offset, MSG_NOSIGNAL);
        if (written < 0 && errno == ENOTSOCK) {
            written = write(fd, data + offset, bytes - offset);
        }
        if (written < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (written == 0) {
            errno = EIO;
            return -1;
        }
        offset += (size_t)written;
    }
    return 0;
}

static int write_nv12_header(
    int fd,
    const struct cleaner_hbn_frame_header *header,
    size_t payload_bytes
) {
    char json[HEADER_BUFFER_BYTES];
    uint8_t prefix[4];
    uint64_t expected;
    int json_bytes;

    if (fd < 0 || header == NULL || !valid_role(header->role) ||
        !safe_token(header->channel_id, 64u) ||
        !valid_timestamp_source(header->timestamp_source) ||
        (header->hardware_synchronized != 0 && header->hardware_synchronized != 1) ||
        (header->hardware_synchronized != 0 &&
         strcmp(header->timestamp_source, "vin_hardware") != 0) ||
        header->capture_monotonic_ns == 0u || header->width < 2u ||
        header->height < 2u || header->width > 8192u || header->height > 8192u ||
        (header->width & 1u) != 0u || (header->height & 1u) != 0u ||
        header->stride_y < header->width || header->stride_uv < header->width) {
        errno = EINVAL;
        return -1;
    }
    expected = (uint64_t)header->stride_y * header->height +
               (uint64_t)header->stride_uv * (header->height / 2u);
    if (expected == 0u || expected > CLEANER_HBN_MAX_FRAME_BYTES ||
        expected != (uint64_t)payload_bytes) {
        errno = EMSGSIZE;
        return -1;
    }

    json_bytes = snprintf(
        json,
        sizeof(json),
        "{\"capture_monotonic_ns\":%" PRIu64
        ",\"channel_id\":\"%s\",\"hardware_synchronized\":%s"
        ",\"height\":%u,\"payload_bytes\":%zu,\"pixel_format\":\"NV12\""
        ",\"protocol\":\"cleaner.hbn-nv12-frame/1.0\",\"role\":\"%s\""
        ",\"sequence\":%" PRIu64 ",\"stride_uv\":%u,\"stride_y\":%u"
        ",\"timestamp_source\":\"%s\",\"width\":%u}",
        header->capture_monotonic_ns,
        header->channel_id,
        header->hardware_synchronized ? "true" : "false",
        header->height,
        payload_bytes,
        header->role,
        header->sequence,
        header->stride_uv,
        header->stride_y,
        header->timestamp_source,
        header->width
    );
    if (json_bytes <= 0 || (size_t)json_bytes >= sizeof(json) || json_bytes > 4096) {
        errno = EOVERFLOW;
        return -1;
    }
    prefix[0] = (uint8_t)(((uint32_t)json_bytes >> 24) & 0xffu);
    prefix[1] = (uint8_t)(((uint32_t)json_bytes >> 16) & 0xffu);
    prefix[2] = (uint8_t)(((uint32_t)json_bytes >> 8) & 0xffu);
    prefix[3] = (uint8_t)((uint32_t)json_bytes & 0xffu);
    if (write_all(fd, prefix, sizeof(prefix)) != 0 ||
        write_all(fd, (const uint8_t *)json, (size_t)json_bytes) != 0) {
        return -1;
    }
    return 0;
}

int cleaner_hbn_write_nv12_planes(
    int fd,
    const struct cleaner_hbn_frame_header *header,
    const uint8_t *plane_y,
    size_t plane_y_bytes,
    const uint8_t *plane_uv,
    size_t plane_uv_bytes
) {
    uint64_t expected_y;
    uint64_t expected_uv;
    uint64_t expected_total;

    if (header == NULL || plane_y == NULL || plane_uv == NULL) {
        errno = EINVAL;
        return -1;
    }
    expected_y = (uint64_t)header->stride_y * header->height;
    expected_uv = (uint64_t)header->stride_uv * (header->height / 2u);
    expected_total = expected_y + expected_uv;
    if (expected_y != (uint64_t)plane_y_bytes ||
        expected_uv != (uint64_t)plane_uv_bytes ||
        expected_total > CLEANER_HBN_MAX_FRAME_BYTES) {
        errno = EMSGSIZE;
        return -1;
    }
    if (write_nv12_header(fd, header, plane_y_bytes + plane_uv_bytes) != 0 ||
        write_all(fd, plane_y, plane_y_bytes) != 0 ||
        write_all(fd, plane_uv, plane_uv_bytes) != 0) {
        return -1;
    }
    return 0;
}

int cleaner_hbn_write_nv12_frame(
    int fd,
    const struct cleaner_hbn_frame_header *header,
    const uint8_t *payload,
    size_t payload_bytes
) {
    uint64_t plane_y_bytes;

    if (header == NULL || payload == NULL) {
        errno = EINVAL;
        return -1;
    }
    plane_y_bytes = (uint64_t)header->stride_y * header->height;
    if (plane_y_bytes > (uint64_t)payload_bytes ||
        plane_y_bytes > CLEANER_HBN_MAX_FRAME_BYTES) {
        errno = EMSGSIZE;
        return -1;
    }
    return cleaner_hbn_write_nv12_planes(
        fd,
        header,
        payload,
        (size_t)plane_y_bytes,
        payload + (size_t)plane_y_bytes,
        payload_bytes - (size_t)plane_y_bytes
    );
}
