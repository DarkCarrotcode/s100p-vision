#include "hbn_vnode_frame_adapter.h"

#include <stdio.h>

int main(void) {
    const struct cleaner_hbn_vnode_ops ops = {
        .getframe = hbn_vnode_getframe,
        .releaseframe = hbn_vnode_releaseframe,
    };
    if (ops.getframe == NULL || ops.releaseframe == NULL) {
        return 1;
    }
    puts("hbn_vnode_getframe_releaseframe_abi_linked");
    return 0;
}
