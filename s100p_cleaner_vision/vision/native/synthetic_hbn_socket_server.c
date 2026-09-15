#define _POSIX_C_SOURCE 200809L

#include "hbn_frame_writer.h"

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

static int emit(int fd, const char *role, const char *channel, uint64_t sequence) {
    uint8_t nv12[12] = {16, 16, 16, 16, 16, 16, 16, 16, 128, 128, 128, 128};
    struct cleaner_hbn_frame_header header = {
        role, channel, sequence, 123456789u + sequence, "host_monotonic", 0,
        4u, 2u, 4u, 4u
    };
    return cleaner_hbn_write_nv12_frame(fd, &header, nv12, sizeof(nv12));
}

int main(int argc, char **argv) {
    int listener = -1;
    int client = -1;
    int result = 1;
    struct stat status;
    struct sockaddr_un address;
    const char *path;

    if (argc != 3 || strcmp(argv[1], "--socket") != 0) {
        fprintf(stderr, "usage: %s --socket ABSOLUTE_NEW_PATH\n", argv[0]);
        return 2;
    }
    path = argv[2];
    if (path[0] != '/' || strlen(path) == 0u || strlen(path) >= sizeof(address.sun_path)) {
        fprintf(stderr, "socket path is not a bounded absolute path\n");
        return 2;
    }
    errno = 0;
    if (lstat(path, &status) == 0 || errno != ENOENT) {
        fprintf(stderr, "socket path must not already exist\n");
        return 2;
    }
    listener = socket(AF_UNIX, SOCK_STREAM, 0);
    if (listener < 0) {
        perror("socket");
        goto cleanup;
    }
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path, path, strlen(path) + 1u);
    if (bind(listener, (struct sockaddr *)&address, sizeof(address)) != 0) {
        perror("bind");
        goto cleanup;
    }
    if (chmod(path, S_IRUSR | S_IWUSR) != 0 || listen(listener, 1) != 0) {
        perror("chmod/listen");
        goto cleanup;
    }
    client = accept(listener, NULL, NULL);
    if (client < 0) {
        perror("accept");
        goto cleanup;
    }
    if (emit(client, "front_left", "j2100-a", 7u) != 0 ||
        emit(client, "front", "j2100-b", 8u) != 0) {
        perror("emit");
        goto cleanup;
    }
    result = 0;

cleanup:
    if (client >= 0) {
        (void)close(client);
    }
    if (listener >= 0) {
        (void)close(listener);
        (void)unlink(path);
    }
    return result;
}
