#include "../vp_sensors.h"

/*
 * Candidate profile derived from the RDK OS 4.0.5 tuning-tool profile:
 *   tuning_imx623lceFov100_cim_isp_1536p/hb_superdev.json
 *
 * The register tables remain entirely inside the board's imx623std plug-in.
 * This source only exposes that installed profile to an isolated copy of the
 * official get_vin_data sample.  It does not modify /app or the device tree.
 */

#define SENSOR_FPS 30
#define SENSOR_WIDTH 1920
#define SENSOR_HEIGHT 1536
#define SENSOR_DATA_TYPE_RAW12 0x2C

/*
 * vp_update_camera_config() adds (1 + link_port) to these three aliases.
 * The values below therefore become 0x40/0x10/0x50 on J2100 Port A, exactly
 * matching the board's installed hb_superdev.json profile.
 */
#define SENSOR_ALIAS_BASE 0x0F
#define MAX96717_ALIAS_BASE 0x3F
#define EEPROM_ALIAS_BASE 0x4F

#define IMX623_LCE_FOV100_EXTRA_MODE 2
#define IMX623_PWL_SENSOR_MODE 5
#define IMX623_CONFIG_INDEX 16384

static camera_config_t imx623_lce_camera_config = {
    .name = "imx623std",
    .addr = SENSOR_ALIAS_BASE,
    .eeprom_addr = EEPROM_ALIAS_BASE,
    .serial_addr = MAX96717_ALIAS_BASE,
    .sensor_mode = IMX623_PWL_SENSOR_MODE,
    .fps = SENSOR_FPS,
    .width = SENSOR_WIDTH,
    .height = SENSOR_HEIGHT,
    .extra_mode = IMX623_LCE_FOV100_EXTRA_MODE,
    .config_index = IMX623_CONFIG_INDEX,
    .calib_lname = "disable",
    .end_flag = CAMERA_CONFIG_END_FLAG,
};

static poc_config_t imx623_lce_poc_config = {
    .addr = 0x28,
    .poc_map = 0x3210,
    .end_flag = POC_CONFIG_END_FLAG,
};

static deserial_config_t imx623_lce_deserial_config = {
    .name = "max96712",
    .link_desp[0] = "imx623std:2@16384",
    .link_desp[1] = "imx623std:2@16384",
    .link_desp[2] = "imx623std:2@16384",
    .link_desp[3] = "imx623std:2@16384",
    .addr = 0x29,
    .poc_cfg = &imx623_lce_poc_config,
    .end_flag = DESERIAL_CONFIG_END_FLAG,
};

static vin_ichn_attr_t imx623_lce_vin_ichn_attr = {
    .width = SENSOR_WIDTH,
    .height = SENSOR_HEIGHT,
    .format = SENSOR_DATA_TYPE_RAW12,
};

static vin_attr_ex_t imx623_lce_vin_attr_ex = {
    .cim_static_attr = {
        .water_level_mark = 0,
    },
};

static vin_ochn_attr_t imx623_lce_vin_ochn_attr = {
    .ddr_en = 1,
    .vin_basic_attr = {
        .format = SENSOR_DATA_TYPE_RAW12,
        .wstride = 0,
        .vstride = 0,
        .pack_mode = 1,
    },
    .pingpong_ring = 1,
    .roi_en = 0,
    .rawds_en = 0,
    .magicNumber = MAGIC_NUMBER,
};

static vin_node_attr_t imx623_lce_vin_node_attr = {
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

vp_sensor_config_t imx623_lce_fov100_1920x1536_raw12_30 = {
    .chip_id_reg = 0,
    .chip_id = 0x623,
    .sensor_i2c_addr_list = {0x10},
    .sensor_name = "imx623std-lce-fov100-1536p30",
    .config_file = "imx623_lce_fov100_1920x1536_raw12_30.c",
    .camera_config = &imx623_lce_camera_config,
    .deserial_node_attr = &imx623_lce_deserial_config,
    .vin_ichn_attr = &imx623_lce_vin_ichn_attr,
    .vin_node_attr = &imx623_lce_vin_node_attr,
    .vin_attr_ex = &imx623_lce_vin_attr_ex,
    .vin_ochn_attr = &imx623_lce_vin_ochn_attr,
    .isp_attr = NULL,
    .isp_ichn_attr = NULL,
    .isp_ochn_attr = NULL,
    .ynr_attr = NULL,
    .sensor_type = SENSOR_TYPE_GMSL_RAW,
};
