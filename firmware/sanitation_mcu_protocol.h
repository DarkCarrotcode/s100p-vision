#ifndef SANITATION_MCU_PROTOCOL_H
#define SANITATION_MCU_PROTOCOL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    SANITATION_MAGIC = 0xA55A,
    SANITATION_ACK_MAGIC = 0x5AA5,
    SANITATION_PROTOCOL_VERSION = 1,
    SANITATION_FRAME_SIZE = 40,
    SANITATION_CRC_OFFSET = 36,
    SANITATION_ACK_FRAME_SIZE = 24,
    SANITATION_ACK_CRC_OFFSET = 20
};

typedef enum {
    SANITATION_ACTION_TURN = 1,
    SANITATION_ACTION_DRIVE = 2,
    SANITATION_ACTION_SET_CLEANER = 3,
    SANITATION_ACTION_STOP = 4
} sanitation_action_t;

typedef enum {
    SANITATION_DECODE_OK = 0,
    SANITATION_DECODE_BAD_LENGTH,
    SANITATION_DECODE_BAD_HEADER,
    SANITATION_DECODE_BAD_ACTION,
    SANITATION_DECODE_BAD_CRC
} sanitation_decode_status_t;

typedef enum {
    SANITATION_ACK_COMPLETED = 0,
    SANITATION_ACK_FAILED = 1,
    SANITATION_ACK_REJECTED = 2
} sanitation_ack_status_t;

typedef enum {
    SANITATION_ENCODE_OK = 0,
    SANITATION_ENCODE_BAD_ARGUMENT,
    SANITATION_ENCODE_BAD_ACTION,
    SANITATION_ENCODE_BAD_STATUS
} sanitation_encode_status_t;

typedef struct {
    uint64_t plan_tag;
    uint32_t command_id;
    sanitation_action_t action;
    bool requires_ack;
    bool cleaning;
    bool preempt;
    float value0;
    float value1;
    float value2;
    uint32_t timeout_ms;
} sanitation_frame_t;

typedef struct {
    uint64_t plan_tag;
    uint32_t command_id;
    sanitation_action_t action;
    sanitation_ack_status_t status;
    bool cleaning;
    bool preempt;
    uint16_t error_code;
} sanitation_ack_t;

static inline uint16_t sanitation_read_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t sanitation_read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t sanitation_read_le64(const uint8_t *p) {
    return (uint64_t)sanitation_read_le32(p) |
           ((uint64_t)sanitation_read_le32(p + 4) << 32);
}

static inline void sanitation_write_le16(uint8_t *p, uint16_t value) {
    p[0] = (uint8_t)(value & UINT16_C(0xFF));
    p[1] = (uint8_t)(value >> 8);
}

static inline void sanitation_write_le32(uint8_t *p, uint32_t value) {
    p[0] = (uint8_t)(value & UINT32_C(0xFF));
    p[1] = (uint8_t)((value >> 8) & UINT32_C(0xFF));
    p[2] = (uint8_t)((value >> 16) & UINT32_C(0xFF));
    p[3] = (uint8_t)(value >> 24);
}

static inline void sanitation_write_le64(uint8_t *p, uint64_t value) {
    sanitation_write_le32(p, (uint32_t)(value & UINT64_C(0xFFFFFFFF)));
    sanitation_write_le32(p + 4, (uint32_t)(value >> 32));
}

static inline float sanitation_read_le_float(const uint8_t *p) {
    const uint32_t bits = sanitation_read_le32(p);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline uint32_t sanitation_crc32(const uint8_t *data, size_t length) {
    uint32_t crc = UINT32_C(0xFFFFFFFF);
    size_t index;
    for (index = 0; index < length; ++index) {
        uint32_t byte = data[index];
        unsigned bit;
        crc ^= byte;
        for (bit = 0; bit < 8; ++bit) {
            const uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (UINT32_C(0xEDB88320) & mask);
        }
    }
    return ~crc;
}

static inline sanitation_decode_status_t sanitation_decode_frame(
    const uint8_t *wire, size_t length, sanitation_frame_t *out
) {
    uint8_t action;
    uint32_t flags;
    if (wire == NULL || out == NULL || length != SANITATION_FRAME_SIZE) {
        return SANITATION_DECODE_BAD_LENGTH;
    }
    if (sanitation_read_le32(wire + SANITATION_CRC_OFFSET) !=
        sanitation_crc32(wire, SANITATION_CRC_OFFSET)) {
        return SANITATION_DECODE_BAD_CRC;
    }
    if (sanitation_read_le16(wire) != SANITATION_MAGIC ||
        wire[2] != SANITATION_PROTOCOL_VERSION) {
        return SANITATION_DECODE_BAD_HEADER;
    }
    action = wire[3];
    if (action < SANITATION_ACTION_TURN || action > SANITATION_ACTION_STOP) {
        return SANITATION_DECODE_BAD_ACTION;
    }
    flags = sanitation_read_le32(wire + 16);
    if ((flags & ~UINT32_C(7)) != 0) {
        return SANITATION_DECODE_BAD_ACTION;
    }
    if ((flags & UINT32_C(4)) != 0 && action != SANITATION_ACTION_STOP) {
        return SANITATION_DECODE_BAD_ACTION;
    }
    if ((flags & UINT32_C(2)) != 0 && action != SANITATION_ACTION_DRIVE) {
        return SANITATION_DECODE_BAD_ACTION;
    }
    out->plan_tag = sanitation_read_le64(wire + 4);
    out->command_id = sanitation_read_le32(wire + 12);
    out->action = (sanitation_action_t)action;
    out->requires_ack = (flags & UINT32_C(1)) != 0;
    out->cleaning = (flags & UINT32_C(2)) != 0;
    out->preempt = (flags & UINT32_C(4)) != 0;
    out->value0 = sanitation_read_le_float(wire + 20);
    out->value1 = sanitation_read_le_float(wire + 24);
    out->value2 = sanitation_read_le_float(wire + 28);
    out->timeout_ms = sanitation_read_le32(wire + 32);
    return SANITATION_DECODE_OK;
}

static inline sanitation_encode_status_t sanitation_encode_ack(
    uint8_t *wire, size_t length, const sanitation_ack_t *ack
) {
    uint8_t flags = 0;
    uint32_t crc;
    if (wire == NULL || ack == NULL || length != SANITATION_ACK_FRAME_SIZE) {
        return SANITATION_ENCODE_BAD_ARGUMENT;
    }
    if (ack->action < SANITATION_ACTION_TURN ||
        ack->action > SANITATION_ACTION_STOP ||
        (ack->cleaning && ack->action != SANITATION_ACTION_DRIVE) ||
        (ack->preempt && ack->action != SANITATION_ACTION_STOP)) {
        return SANITATION_ENCODE_BAD_ACTION;
    }
    if (ack->status < SANITATION_ACK_COMPLETED ||
        ack->status > SANITATION_ACK_REJECTED ||
        ((ack->status == SANITATION_ACK_COMPLETED) != (ack->error_code == 0))) {
        return SANITATION_ENCODE_BAD_STATUS;
    }
    if (ack->cleaning) {
        flags |= UINT8_C(1);
    }
    if (ack->preempt) {
        flags |= UINT8_C(2);
    }
    sanitation_write_le16(wire, SANITATION_ACK_MAGIC);
    wire[2] = SANITATION_PROTOCOL_VERSION;
    wire[3] = (uint8_t)ack->status;
    sanitation_write_le64(wire + 4, ack->plan_tag);
    sanitation_write_le32(wire + 12, ack->command_id);
    wire[16] = (uint8_t)ack->action;
    wire[17] = flags;
    sanitation_write_le16(wire + 18, ack->error_code);
    crc = sanitation_crc32(wire, SANITATION_ACK_CRC_OFFSET);
    sanitation_write_le32(wire + SANITATION_ACK_CRC_OFFSET, crc);
    return SANITATION_ENCODE_OK;
}

#ifdef __cplusplus
}
#endif

#endif
