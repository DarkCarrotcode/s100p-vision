param(
    [Parameter(Mandatory = $true)] [string]$Url,
    [Parameter(Mandatory = $true)] [long]$TotalBytes,
    [Parameter(Mandatory = $true)] [string]$PrefixPath,
    [Parameter(Mandatory = $true)] [string]$ChunkDirectory,
    [Parameter(Mandatory = $true)] [string]$OutputPath,
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-fA-F]{64}$')]
    [string]$ExpectedSha256,
    [ValidateRange(1048576, 67108864)] [long]$ChunkBytes = 8388608,
    [ValidateRange(1, 32)] [int]$Connections = 12
)

$ErrorActionPreference = 'Stop'
$prefix = Get-Item -LiteralPath $PrefixPath
$prefixLength = [long]$prefix.Length
if ($prefixLength -le 0 -or $prefixLength -ge $TotalBytes) {
    throw "Prefix length $prefixLength must be between 1 and $($TotalBytes - 1)."
}
$prefixStream = [System.IO.File]::OpenRead($prefix.FullName)
try {
    $signature = New-Object byte[] 4
    if ($prefixStream.Read($signature, 0, 4) -ne 4) {
        throw 'Prefix is too short to contain a ZIP local-file signature.'
    }
} finally { $prefixStream.Dispose() }
$signatureHex = ($signature | ForEach-Object { $_.ToString('x2') }) -join ''
if ($signatureHex -ne '504b0304') {
    throw "Prefix does not begin at ZIP byte zero: expected 504b0304, got $signatureHex."
}
$chunkRoot = New-Item -ItemType Directory -Force -Path $ChunkDirectory
$chunks = @()
$cursor = $prefixLength
while ($cursor -lt $TotalBytes) {
    $end = [Math]::Min($TotalBytes - 1, $cursor + $ChunkBytes - 1)
    $path = Join-Path $chunkRoot.FullName ("chunk_{0}_{1}.bin" -f $cursor, $end)
    $chunks += [pscustomobject]@{
        Start = $cursor
        End = $end
        Length = $end - $cursor + 1
        Path = $path
        Process = $null
    }
    $cursor = $end + 1
}
$pending = @($chunks | Where-Object {
    -not (Test-Path -LiteralPath $_.Path) -or (Get-Item -LiteralPath $_.Path).Length -ne $_.Length
})
Write-Host "Prepared $($pending.Count) missing chunks after $prefixLength prefix bytes."

for ($offset = 0; $offset -lt $pending.Count; $offset += $Connections) {
    $batchEnd = [Math]::Min($pending.Count - 1, $offset + $Connections - 1)
    $batch = @($pending[$offset..$batchEnd])
    foreach ($chunk in $batch) {
        $arguments = @(
            '-L', '--fail', '--silent', '--show-error',
            '--retry', '12', '--retry-delay', '2', '--retry-all-errors',
            '--range', "$($chunk.Start)-$($chunk.End)",
            '--output', $chunk.Path,
            $Url
        )
        $chunk.Process = Start-Process -FilePath 'curl.exe' -ArgumentList $arguments -PassThru -WindowStyle Hidden
    }
    foreach ($chunk in $batch) {
        $chunk.Process.WaitForExit()
        if ($chunk.Process.ExitCode -ne 0) {
            throw "curl failed for chunk $($chunk.Start)-$($chunk.End) with exit code $($chunk.Process.ExitCode)."
        }
        $actual = (Get-Item -LiteralPath $chunk.Path).Length
        if ($actual -ne $chunk.Length) {
            throw "Chunk $($chunk.Start)-$($chunk.End) has $actual bytes; expected $($chunk.Length)."
        }
    }
    Write-Host "Verified chunks $offset through $batchEnd of $($pending.Count - 1)."
}

$outputParent = Split-Path -Parent $OutputPath
if ($outputParent) { New-Item -ItemType Directory -Force -Path $outputParent | Out-Null }
$destination = [System.IO.File]::Open($OutputPath, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
try {
    $sourcePaths = @($prefix.FullName) + @($chunks | Sort-Object Start | ForEach-Object { $_.Path })
    foreach ($sourcePath in $sourcePaths) {
        $source = [System.IO.File]::OpenRead($sourcePath)
        try { $source.CopyTo($destination) } finally { $source.Dispose() }
    }
} finally { $destination.Dispose() }

$assembledLength = (Get-Item -LiteralPath $OutputPath).Length
if ($assembledLength -ne $TotalBytes) {
    throw "Assembled file has $assembledLength bytes; expected $TotalBytes."
}
$actualSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $OutputPath).Hash.ToLowerInvariant()
if ($actualSha256 -ne $ExpectedSha256.ToLowerInvariant()) {
    throw "Assembled SHA-256 mismatch: $actualSha256; expected $($ExpectedSha256.ToLowerInvariant())."
}
Write-Host "Assembled and SHA-256 verified $OutputPath ($assembledLength bytes, $actualSha256)."
