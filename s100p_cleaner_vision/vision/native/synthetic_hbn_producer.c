#include "hbn_frame_writer.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int emit(
    const char *role,
    const char *channel,
    uint64_t sequence,
    uint64_t capture_ns,
    uint8_t marker
) {
    uint8_t nv12[18] = {
        16, 16, 16, 16, 99, 99,
        16, 16, 16, 16, 99, 99,
        128, 128, 128, 128, 77, 77
    };
    struct cleaner_hbn_frame_header header = {
        role,
        channel,
        sequence,
        capture_ns,
        "host_monotonic",
        0,
        4,
        2,
        6,
        6
    };
    nv12[0] = marker;
    return cleaner_hbn_write_nv12_frame(STDOUT_FILENO, &header, nv12, sizeof(nv12));
}

int main(void) {
    if (emit("front_left", "j2100-a", 7u, 123456789u, 16u) != 0 ||
        emit("front", "j2100-b", 8u, 123456999u, 32u) != 0) {
        fprintf(stderr, "synthetic HBN producer failed: %s\n", strerror(errno));
        return 1;
    }
    return 0;
}
