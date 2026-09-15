#include "sanitation_mcu_protocol.h"

#include <stdio.h>
#include <string.h>


static const uint8_t k_drive_cleaning_command[SANITATION_FRAME_SIZE] = {
    0x5a, 0xa5, 0x01, 0x02, 0xef, 0xcd, 0xab, 0x89,
    0x67, 0x45, 0x23, 0x01, 0x07, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0xa0, 0x3f,
    0x66, 0x66, 0xe6, 0x3e, 0x00, 0x00, 0x00, 0x00,
    0xc4, 0x09, 0x00, 0x00, 0xc9, 0x07, 0xcf, 0x14
};

static const uint8_t k_drive_completed_ack[SANITATION_ACK_FRAME_SIZE] = {
    0xa5, 0x5a, 0x01, 0x00, 0xef, 0xcd, 0xab, 0x89,
    0x67, 0x45, 0x23, 0x01, 0x07, 0x00, 0x00, 0x00,
    0x02, 0x01, 0x00, 0x00, 0xb6, 0x6b, 0x61, 0xc5
};


static int fail(const char *message) {
    fprintf(stderr, "sanitation protocol self-test failed: %s\n", message);
    return 1;
}


int main(void) {
    sanitation_frame_t command;
    sanitation_ack_t ack;
    uint8_t wire[SANITATION_ACK_FRAME_SIZE];

    if (sanitation_decode_frame(
            k_drive_cleaning_command,
            sizeof(k_drive_cleaning_command),
            &command) != SANITATION_DECODE_OK) {
        return fail("golden command did not decode");
    }
    if (command.plan_tag != UINT64_C(0x0123456789abcdef) ||
        command.command_id != UINT32_C(7) ||
        command.action != SANITATION_ACTION_DRIVE ||
        !command.requires_ack || !command.cleaning || command.preempt ||
        command.value0 != 1.25f || command.value1 != 0.45f ||
        command.timeout_ms != UINT32_C(2500)) {
        return fail("decoded command fields differ from the golden vector");
    }

    memset(&ack, 0, sizeof(ack));
    ack.plan_tag = command.plan_tag;
    ack.command_id = command.command_id;
    ack.action = command.action;
    ack.status = SANITATION_ACK_COMPLETED;
    ack.cleaning = command.cleaning;
    if (sanitation_encode_ack(wire, sizeof(wire), &ack) != SANITATION_ENCODE_OK) {
        return fail("completed ACK did not encode");
    }
    if (memcmp(wire, k_drive_completed_ack, sizeof(wire)) != 0) {
        return fail("encoded ACK differs from the golden vector");
    }

    ack.action = SANITATION_ACTION_TURN;
    if (sanitation_encode_ack(wire, sizeof(wire), &ack) !=
        SANITATION_ENCODE_BAD_ACTION) {
        return fail("illegal cleaning TURN was not rejected");
    }
    ack.action = SANITATION_ACTION_DRIVE;
    ack.status = SANITATION_ACK_FAILED;
    if (sanitation_encode_ack(wire, sizeof(wire), &ack) !=
        SANITATION_ENCODE_BAD_STATUS) {
        return fail("failed ACK with error_code=0 was not rejected");
    }

    puts("sanitation protocol self-test passed");
    return 0;
}
