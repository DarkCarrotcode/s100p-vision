param(
    [string]$PortName = "COM6",
    [int]$BaudRate = 921600
)

$ErrorActionPreference = "Stop"

function Read-SerialWindow {
    param(
        [System.IO.Ports.SerialPort]$Port,
        [int]$Milliseconds
    )
    $deadline = [DateTime]::UtcNow.AddMilliseconds($Milliseconds)
    $builder = [System.Text.StringBuilder]::new()
    while ([DateTime]::UtcNow -lt $deadline) {
        if ($Port.BytesToRead -gt 0) {
            [void]$builder.Append($Port.ReadExisting())
        }
        Start-Sleep -Milliseconds 50
    }
    if ($Port.BytesToRead -gt 0) {
        [void]$builder.Append($Port.ReadExisting())
    }
    return $builder.ToString()
}

function Write-SerialLine {
    param(
        [System.IO.Ports.SerialPort]$Port,
        [string]$Text
    )
    $Port.Write($Text + "`r")
}

function Clean-SerialText {
    param([string]$Text)
    $withoutAnsi = [regex]::Replace($Text, "`e\[[0-9;?]*[ -/]*[@-~]", "")
    return $withoutAnsi.Replace("`0", "")
}

$serial = [System.IO.Ports.SerialPort]::new(
    $PortName,
    $BaudRate,
    [System.IO.Ports.Parity]::None,
    8,
    [System.IO.Ports.StopBits]::One
)
$serial.DtrEnable = $false
$serial.RtsEnable = $false
$serial.Handshake = [System.IO.Ports.Handshake]::None
$serial.ReadTimeout = 250
$serial.WriteTimeout = 2000
$serial.Encoding = [System.Text.Encoding]::ASCII

try {
    $serial.Open()
    $transcript = Read-SerialWindow -Port $serial -Milliseconds 500
    Write-SerialLine -Port $serial -Text ""
    $transcript += Read-SerialWindow -Port $serial -Milliseconds 1500

    if ($transcript -match "(?i)(login|password):\s*$") {
        throw "COM6 requires interactive login; no username, password or RNDIS command was sent."
    }
    if ($transcript -notmatch "(?m)[#$]\s*$") {
        Write-SerialLine -Port $serial -Text ""
        $transcript += Read-SerialWindow -Port $serial -Milliseconds 1000
    }
    if ($transcript -notmatch "(?m)[#$]\s*$") {
        throw "COM6 did not present a Linux shell prompt; no RNDIS command was sent."
    }

    Write-SerialLine -Port $serial -Text "printf '__CODEX_MAIN_ID__ '; uname -srm; printf '__CODEX_MAIN_ID_END__\n'"
    $identity = Read-SerialWindow -Port $serial -Milliseconds 2000
    $transcript += $identity
    $identityClean = Clean-SerialText -Text $identity
    if (
        $identityClean -notmatch "__CODEX_MAIN_ID__" -or
        $identityClean -notmatch "\bLinux\b" -or
        $identityClean -notmatch "\baarch64\b" -or
        $identityClean -notmatch "__CODEX_MAIN_ID_END__"
    ) {
        $escapedIdentity = $identityClean.Replace("`r", "<CR>").Replace("`n", "<LF>")
        throw "COM6 did not identify as the Linux/aarch64 main domain; no RNDIS command was sent. Identity transcript: $escapedIdentity"
    }

    $commands = @(
        "/usr/bin/usb-gadget.sh stop adb || true",
        "/usr/bin/usb-gadget.sh start rndis",
        "/usr/sbin/ip link set usb0 up",
        "/usr/sbin/ip address replace 192.168.137.10/24 dev usb0"
    )
    Write-SerialLine -Port $serial -Text "printf '__CODEX_RNDIS_BEGIN__\n'"
    foreach ($command in $commands) {
        Write-SerialLine -Port $serial -Text $command
        $transcript += Read-SerialWindow -Port $serial -Milliseconds 1500
    }
    Write-SerialLine -Port $serial -Text "/usr/sbin/ip -o link show dev usb0; /usr/sbin/ip -o -4 address show dev usb0; printf '__CODEX_RNDIS_DONE__\n'"
    $verification = Read-SerialWindow -Port $serial -Milliseconds 2500
    $transcript += $verification
    $verificationClean = Clean-SerialText -Text $verification
    if (
        $verificationClean -notmatch "usb0:\s+<[^>]*\bUP\b[^>]*>" -or
        $verificationClean -notmatch "inet\s+192\.168\.137\.10/24\b" -or
        $verificationClean -notmatch "__CODEX_RNDIS_DONE__"
    ) {
        throw "RNDIS commands were sent, but usb0 did not verify UP with 192.168.137.10/24."
    }

    [pscustomobject]@{
        port = $PortName
        baud = $BaudRate
        main_domain_verified = $true
        rndis_commands_sent = 4
        usb0_verified = $true
        usb0_address = "192.168.137.10/24"
        serial_transcript = (Clean-SerialText -Text $transcript)
    } | ConvertTo-Json -Depth 4
}
finally {
    if ($serial.IsOpen) {
        $serial.Close()
    }
    $serial.Dispose()
}
