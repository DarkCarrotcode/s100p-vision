#include "../vp_sensors.h"

/*
 * Candidate profile for the Baolong/BLDCAS ISX031 GMSL2 module reported by
 * the operator.  The sensor plug-in and BLDCAS extra-mode are supplied by
 * hobot-camera 4.0.5 on the target board.  This file contains no register
 * table: the vendor plug-in remains the single source of those settings.
 *
 * This profile is deliberately kept outside /app/multimedia_samples.  It is
 * added to a temporary copy of the official sample by the companion build
 * script, so the RDK installation is not modified.
 */

#define SENSOR_FPS 30
#define SENSOR_WIDTH 1920
#define SENSOR_HEIGHT 1536
#define ISX031_PHYSICAL_I2C_ADDRESS 0x1A
#define MAX96717_PHYSICAL_I2C_ADDRESS 0x40
#define ISX031_BLDCAS_EXTRA_MODE 12
#define SENSOR_CONFIG_TRIGGER_SHUTTER 0x200

static camera_config_t isx031_bldcas_camera_config = {
    .name = "isx031std",
    .addr = ISX031_PHYSICAL_I2C_ADDRESS,
    .eeprom_addr = 0x00,
    .serial_addr = MAX96717_PHYSICAL_I2C_ADDRESS,
    .sensor_mode = NORMAL_M,
    .fps = SENSOR_FPS,
    .width = SENSOR_WIDTH,
    .height = SENSOR_HEIGHT,
    .extra_mode = ISX031_BLDCAS_EXTRA_MODE,
    /* Same trigger-shutter bit used by the RDK S100 automotive YUV sample. */
    .config_index = SENSOR_CONFIG_TRIGGER_SHUTTER,
    .calib_lname = "disable",
    .end_flag = CAMERA_CONFIG_END_FLAG,
};

static poc_config_t isx031_bldcas_poc_config = {
    .addr = 0x28,
    .poc_map = 0x3210,
    .end_flag = POC_CONFIG_END_FLAG,
};

static deserial_config_t isx031_bldcas_deserial_config = {
    .name = "max96712",
    .link_desp[0] = "isx031std:12@512",
    .link_desp[1] = "isx031std:12@512",
    .link_desp[2] = "isx031std:12@512",
    .link_desp[3] = "isx031std:12@512",
    .addr = 0x29,
    .poc_cfg = &isx031_bldcas_poc_config,
    .end_flag = DESERIAL_CONFIG_END_FLAG,
};

static vin_ichn_attr_t isx031_bldcas_vin_ichn_attr = {
    .width = SENSOR_WIDTH,
    .height = SENSOR_HEIGHT,
    .format = SENSOR_DATA_TYPE_YUV422,
};

static vin_attr_ex_t isx031_bldcas_vin_attr_ex = {
    .cim_static_attr = {
        .water_level_mark = 0,
    },
};

static vin_ochn_attr_t isx031_bldcas_vin_ochn_attr = {
    .ddr_en = 1,
    .vin_basic_attr = {
        .format = SENSOR_DATA_TYPE_YUV422,
        .wstride = 0,
        .vstride = 0,
        .pack_mode = 1,
    },
    .pingpong_ring = 1,
    .roi_en = 0,
    .rawds_en = 0,
    .magicNumber = MAGIC_NUMBER,
};

static vin_node_attr_t isx031_bldcas_vin_node_attr = {
    .vcon_attr = {
        .bus_main = 3,
        .bus_second = 3,
    },
    .cim_attr = {
        .mipi_en = 1,
        .cim_isp_flyby = 0,
        .cim_pym_flyby = 0,
        .mipi_rx = 4,
        .vc_index = 0,
        .ipi_channels = 1,
        .y_uv_swap = 0,
        .func = {
            .enable_frame_id = 1,
            .set_init_frame_id = 1,
            .enable_pattern = 0,
            .lpwm_trig_sel = (int32_t)LPWM_CHN_INVALID,
        },
        .rdma_input = {
            .rdma_en = 0,
            .stride = 0,
            .pack_mode = 1,
            .buff_num = 6,
        },
    },
};

vp_sensor_config_t isx031_bldcas_1920x1536_yuv30 = {
    .chip_id_reg = 0,
    .chip_id = 0x031,
    .sensor_i2c_addr_list = {ISX031_PHYSICAL_I2C_ADDRESS},
    .sensor_name = "isx031std-bldcas-1536p30",
    .config_file = "isx031_bldcas_1920x1536_yuv30.c",
    .camera_config = &isx031_bldcas_camera_config,
    .deserial_node_attr = &isx031_bldcas_deserial_config,
    .vin_ichn_attr = &isx031_bldcas_vin_ichn_attr,
    .vin_node_attr = &isx031_bldcas_vin_node_attr,
    .vin_attr_ex = &isx031_bldcas_vin_attr_ex,
    .vin_ochn_attr = &isx031_bldcas_vin_ochn_attr,
    .isp_attr = NULL,
    .isp_ichn_attr = NULL,
    .isp_ochn_attr = NULL,
    .ynr_attr = NULL,
    .sensor_type = SENSOR_TYPE_GMSL_YUV,
};
