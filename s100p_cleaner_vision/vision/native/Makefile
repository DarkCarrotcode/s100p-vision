CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -pedantic

.PHONY: all check check-board clean

all: synthetic_hbn_producer synthetic_hbn_socket_server test_hbn_frame_writer

synthetic_hbn_producer: synthetic_hbn_producer.c hbn_frame_writer.c hbn_frame_writer.h
	$(CC) $(CFLAGS) synthetic_hbn_producer.c hbn_frame_writer.c -o $@

test_hbn_frame_writer: test_hbn_frame_writer.c hbn_frame_writer.c hbn_frame_writer.h
	$(CC) $(CFLAGS) test_hbn_frame_writer.c hbn_frame_writer.c -o $@

synthetic_hbn_socket_server: synthetic_hbn_socket_server.c hbn_frame_writer.c hbn_frame_writer.h
	$(CC) $(CFLAGS) synthetic_hbn_socket_server.c hbn_frame_writer.c -o $@

check: test_hbn_frame_writer synthetic_hbn_producer synthetic_hbn_socket_server
	./test_hbn_frame_writer

test_hbn_vnode_frame_adapter: test_hbn_vnode_frame_adapter.c hbn_vnode_frame_adapter.c hbn_vnode_frame_adapter.h hbn_frame_writer.c hbn_frame_writer.h
	$(CC) $(CFLAGS) -isystem /usr/hobot/include test_hbn_vnode_frame_adapter.c hbn_vnode_frame_adapter.c hbn_frame_writer.c -o $@

check_hbn_vnode_abi: check_hbn_vnode_abi.c hbn_vnode_frame_adapter.h
	$(CC) $(CFLAGS) -isystem /usr/hobot/include check_hbn_vnode_abi.c -L/usr/hobot/lib -lvpf -o $@

check-board: check test_hbn_vnode_frame_adapter check_hbn_vnode_abi
	./test_hbn_vnode_frame_adapter
	./check_hbn_vnode_abi

clean:
	rm -f synthetic_hbn_producer synthetic_hbn_socket_server test_hbn_frame_writer test_hbn_vnode_frame_adapter check_hbn_vnode_abi
