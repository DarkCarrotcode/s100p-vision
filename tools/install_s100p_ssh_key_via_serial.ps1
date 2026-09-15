param(
    [Parameter(Mandatory = $true)]
    [string]$PublicKeyPath,
    [string]$PortName = "COM6",
    [int]$BaudRate = 921600
)

$ErrorActionPreference = "Stop"

function Read-SerialWindow {
    param([System.IO.Ports.SerialPort]$Port, [int]$Milliseconds)
    $deadline = [DateTime]::UtcNow.AddMilliseconds($Milliseconds)
    $builder = [System.Text.StringBuilder]::new()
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

$publicKey = (Get-Content -LiteralPath $PublicKeyPath -Raw).Trim()
if ($publicKey -notmatch '^ssh-ed25519\s+[A-Za-z0-9+/=]+(?:\s+.*)?$') {
    throw "PublicKeyPath is not a single ED25519 OpenSSH public key."
}
$encodedPublicKey = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($publicKey))

$serial = [System.IO.Ports.SerialPort]::new(
    $PortName, $BaudRate, [System.IO.Ports.Parity]::None, 8,
    [System.IO.Ports.StopBits]::One
)
$serial.DtrEnable = $false
$serial.RtsEnable = $false
$serial.Handshake = [System.IO.Ports.Handshake]::None
$serial.ReadTimeout = 250
$serial.WriteTimeout = 2000
$serial.Encoding = [Text.Encoding]::ASCII

try {
    $serial.Open()
    [void](Read-SerialWindow -Port $serial -Milliseconds 500)
    Write-SerialLine -Port $serial -Text ""
    $prompt = Clean-SerialText (Read-SerialWindow -Port $serial -Milliseconds 1200)
    if ($prompt -match '(?i)(login|password):\s*$') {
        throw "COM6 requires interactive login; no credential or command was sent."
    }
    if ($prompt -notmatch '(?m)[#$]\s*$') {
        throw "COM6 did not present a Linux shell prompt; no key was installed."
    }

    Write-SerialLine -Port $serial -Text "printf '__CODEX_MAIN_ID__ '; uname -srm; printf ' '; cat /sys/firmware/devicetree/base/model 2>/dev/null; printf '__CODEX_MAIN_ID_END__\n'"
    $identity = Clean-SerialText (Read-SerialWindow -Port $serial -Milliseconds 2200)
    if ($identity -notmatch '__CODEX_MAIN_ID__' -or $identity -notmatch '\bLinux\b' -or $identity -notmatch '\baarch64\b' -or $identity -notmatch 'RDK S100P' -or $identity -notmatch '__CODEX_MAIN_ID_END__') {
        throw "COM6 did not identify as the expected Linux/aarch64 RDK S100P; no key was installed."
    }

    $command = "install -d -m 700 /root/.ssh; printf '%s' '$encodedPublicKey' | base64 -d > /tmp/codex_s100p_key.pub; grep -Fqx -f /tmp/codex_s100p_key.pub /root/.ssh/authorized_keys 2>/dev/null || cat /tmp/codex_s100p_key.pub >> /root/.ssh/authorized_keys; printf '\n' >> /root/.ssh/authorized_keys; sed -i '/^$/d' /root/.ssh/authorized_keys; chmod 600 /root/.ssh/authorized_keys; rm -f /tmp/codex_s100p_key.pub; printf '__CODEX_KEY_OK__ '; ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub; printf '__CODEX_KEY_END__\n'"
    Write-SerialLine -Port $serial -Text $command
    $result = Clean-SerialText (Read-SerialWindow -Port $serial -Milliseconds 3500)
    if ($result -notmatch '__CODEX_KEY_OK__' -or $result -notmatch 'SHA256:[A-Za-z0-9+/]+' -or $result -notmatch '__CODEX_KEY_END__') {
        throw "The board did not confirm key installation and host fingerprint."
    }

    [pscustomobject]@{
        port = $PortName
        main_domain_verified = $true
        public_key_appended_without_overwrite = $true
        board_confirmation = $result
    } | ConvertTo-Json -Depth 3
}
finally {
    if ($serial.IsOpen) { $serial.Close() }
    $serial.Dispose()
}
