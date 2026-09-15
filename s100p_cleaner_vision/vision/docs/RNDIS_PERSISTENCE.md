# RDK S100P USB-RNDIS 持久化

日期：2026-09-08

2026-09-09 在整板硬件 RESET 后复核：COM6 为 Main Ubuntu 域、COM5 为 MCU 域；
`hobot-usb-gadget.service` 为 `enabled/active`，ConfigFS 实际绑定 `rndis.0`，
`usb0=192.168.137.10/24`，SSH 监听 22 端口。Windows “以太网 3”重新枚举为
Remote NDIS Compatible Device，静态地址 `192.168.137.1/24`、DHCP 关闭、无默认网关，
TCP/22 和登录均通过。现有 drop-in 已完成预期恢复，因此没有创建第二套 unit 或重复网络配置。

目标主机为 `D-Robotics RDK S100P V1P0`，板端 `usb0=192.168.137.10/24`，Windows
Remote NDIS 网卡为 `192.168.137.1/24`，不配置默认网关。

板端原始状态：

- `/lib/systemd/system/hobot-adbd.service` 已启用，会在开机执行
  `/usr/bin/usb-gadget.sh start adb`。
- `/lib/systemd/system/hobot-usb-gadget.service` 未启用，且使用与当前成功恢复脚本不同的
  `/etc/init.d/usb-gadget.sh`。
- 两个脚本 SHA-256 不相同，所以不直接启用原始 RNDIS unit。

部署文件：

```text
/etc/systemd/system/hobot-usb-gadget.service.d/override.conf
```

该 drop-in 保留原厂 unit 名称，清空错误的启动命令，使用当前
`/usr/bin/usb-gadget.sh restart rndis`，再设置 `usb0` 地址和链路状态。它与
`hobot-adbd.service` 冲突，部署时禁用后者，避免两种 Gadget 模式在开机时竞争。

部署后检查：

```bash
systemctl is-enabled hobot-usb-gadget.service
systemctl is-active hobot-usb-gadget.service
systemctl is-enabled hobot-adbd.service
systemctl cat hobot-usb-gadget.service
ip -br address show usb0
```

预期：RNDIS unit 为 `enabled/active`，ADB unit 为 `disabled`，`usb0` 为
`UP 192.168.137.10/24`。

不重启整板的恢复方式：

```bash
systemctl restart hobot-usb-gadget.service
```

串口兜底方式（Main 域，921600/8N1/无流控）：

```bash
/usr/bin/usb-gadget.sh stop adb || true
/usr/bin/usb-gadget.sh start rndis
/usr/sbin/ip link set usb0 up
/usr/sbin/ip address replace 192.168.137.10/24 dev usb0
```

回退：先从 Main 域串口连接，禁用 RNDIS unit，删除 drop-in，再启用原厂 ADB unit；只有
操作者明确需要恢复 ADB 时才执行：

```bash
systemctl disable --now hobot-usb-gadget.service
rm /etc/systemd/system/hobot-usb-gadget.service.d/override.conf
systemctl daemon-reload
systemctl enable --now hobot-adbd.service
```

这份持久化不修改 ION、DTB、cleaner-ai、Qwen、SenseVoice 或 MCU 配置。
