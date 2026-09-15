#include "hbn_frame_writer.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int expect_failure(
    int fd,
    struct cleaner_hbn_frame_header *header,
    const uint8_t *payload,
    size_t bytes,
    int wanted_errno
) {
    errno = 0;
    if (cleaner_hbn_write_nv12_frame(fd, header, payload, bytes) != -1 ||
        errno != wanted_errno) {
        fprintf(stderr, "expected errno %d, received %d\n", wanted_errno, errno);
        return -1;
    }
    return 0;
}

int main(void) {
    int pipe_fd[2];
    int socket_fd[2];
    uint8_t payload[12] = {16, 16, 16, 16, 16, 16, 16, 16, 128, 128, 128, 128};
    struct cleaner_hbn_frame_header header = {
        "front", "j2100-b", 1u, 123456789u, "host_monotonic", 0,
        4u, 2u, 4u, 4u
    };
    if (pipe(pipe_fd) != 0) {
        perror("pipe");
        return 1;
    }
    if (cleaner_hbn_write_nv12_frame(pipe_fd[1], &header, payload, sizeof(payload)) != 0) {
        perror("valid frame");
        return 1;
    }
    header.role = "rear";
    if (expect_failure(pipe_fd[1], &header, payload, sizeof(payload), EINVAL) != 0) {
        return 1;
    }
    header.role = "front";
    if (expect_failure(pipe_fd[1], &header, payload, sizeof(payload) - 1u, EMSGSIZE) != 0) {
        return 1;
    }
    header.hardware_synchronized = 1;
    if (expect_failure(pipe_fd[1], &header, payload, sizeof(payload), EINVAL) != 0) {
        return 1;
    }
    if (close(pipe_fd[0]) != 0 || close(pipe_fd[1]) != 0) {
        perror("close");
        return 1;
    }
    header.hardware_synchronized = 0;
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, socket_fd) != 0) {
        perror("socketpair");
        return 1;
    }
    if (close(socket_fd[1]) != 0) {
        perror("close peer");
        return 1;
    }
    if (expect_failure(socket_fd[0], &header, payload, sizeof(payload), EPIPE) != 0) {
        return 1;
    }
    if (close(socket_fd[0]) != 0) {
        perror("close writer");
        return 1;
    }
    return 0;
}
