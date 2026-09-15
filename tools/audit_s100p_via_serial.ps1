param(
    [string]$PortName = "COM6",
    [int]$BaudRate = 921600
)

$ErrorActionPreference = "Stop"

function Read-SerialWindow {
    param([System.IO.Ports.SerialPort]$Port, [int]$Milliseconds)
    $deadline = [DateTime]::UtcNow.AddMilliseconds($Milliseconds)
    $builder = [Text.StringBuilder]::new()
    while ([DateTime]::UtcNow -lt $deadline) {
        if ($Port.BytesToRead -gt 0) { [void]$builder.Append($Port.ReadExisting()) }
        Start-Sleep -Milliseconds 50
    }
    if ($Port.BytesToRead -gt 0) { [void]$builder.Append($Port.ReadExisting()) }
    return $builder.ToString()
}

function Write-SerialLine {
    param([System.IO.Ports.SerialPort]$Port, [string]$Text)
    $Port.Write($Text + "`r")
}

function Clean-SerialText {
    param([string]$Text)
    $withoutAnsi = [regex]::Replace($Text, "`e\[[0-9;?]*[ -/]*[@-~]", "")
    return $withoutAnsi.Replace("`0", "")
}

$serial = [IO.Ports.SerialPort]::new(
    $PortName, $BaudRate, [IO.Ports.Parity]::None, 8,
    [IO.Ports.StopBits]::One
)
$serial.DtrEnable = $false
$serial.RtsEnable = $false
$serial.Handshake = [IO.Ports.Handshake]::None
$serial.ReadTimeout = 250
$serial.WriteTimeout = 2000
$serial.Encoding = [Text.Encoding]::ASCII

try {
    $serial.Open()
    [void](Read-SerialWindow -Port $serial -Milliseconds 500)
    Write-SerialLine -Port $serial -Text ""
    $prompt = Clean-SerialText (Read-SerialWindow -Port $serial -Milliseconds 1200)
    if ($prompt -match '(?i)(login|password):\s*$') {
        throw "COM6 requires interactive login; no credential or audit command was sent."
    }
    if ($prompt -notmatch '(?m)[#$]\s*$') {
        throw "COM6 did not present a Linux shell prompt; no audit command was sent."
    }

    $commands = @(
        "printf '__AUDIT_ID__ '; uname -srm; printf ' model='; cat /sys/firmware/devicetree/base/model 2>/dev/null; printf '\n'",
        "printf '__AUDIT_HOST_KEY__ '; cat /etc/ssh/ssh_host_ed25519_key.pub; ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub",
        "printf '__AUDIT_NET__\n'; ip -br addr; systemctl is-enabled hobot-usb-gadget.service; systemctl is-active hobot-usb-gadget.service; systemctl is-enabled hobot-adbd.service; systemctl is-active hobot-adbd.service",
        "printf '__AUDIT_BOOT_FILES__\n'; find /boot -maxdepth 2 -type f \( -name '*.conf' -o -name 'config.txt' -o -name '*.env' \) -print 2>/dev/null | sort",
        "printf '__AUDIT_OVERLAYS__\n'; grep -RniE 'overlay|ar0820|max96712|max9295|gmsl' /boot/config.txt /boot/extlinux /boot/*.conf /boot/*.env 2>/dev/null | head -n 160 || true",
        'printf ''__AUDIT_ROS__\n''; bash -lc ''source /opt/ros/humble/setup.bash; command -v ros2; python3 -c "import rclpy; print(\"rclpy=ok\")"''',
        "printf '__AUDIT_PACKAGES__\n'; dpkg-query -W 'hobot-camera*' 'hobot-dnn*' 'hobot-multimedia*' 2>/dev/null | sort",
        "printf '__AUDIT_RESOURCES__\n'; df -B1 / /opt; grep -E 'MemAvailable|SwapTotal' /proc/meminfo; systemctl is-active cleaner-ai.service; systemctl show cleaner-ai.service -p NRestarts --value",
        "printf '__AUDIT_DONE__\n'"
    )
    $transcript = [Text.StringBuilder]::new()
    foreach ($command in $commands) {
        Write-SerialLine -Port $serial -Text $command
        [void]$transcript.Append((Read-SerialWindow -Port $serial -Milliseconds 2200))
    }
    $clean = Clean-SerialText ($transcript.ToString())
    if ($clean -notmatch '__AUDIT_ID__' -or $clean -notmatch '\bLinux\b' -or $clean -notmatch '\baarch64\b' -or $clean -notmatch 'RDK S100P' -or $clean -notmatch '__AUDIT_DONE__') {
        throw "Serial audit did not return a complete RDK S100P transcript."
    }
    $clean
}
finally {
    if ($serial.IsOpen) { $serial.Close() }
    $serial.Dispose()
}
