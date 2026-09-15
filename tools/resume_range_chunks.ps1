param(
    [Parameter(Mandatory = $true)]
    [string]$Url,

    [Parameter(Mandatory = $true)]
    [long]$TotalBytes,

    [Parameter(Mandatory = $true)]
    [string]$PrefixPath,

    [Parameter(Mandatory = $true)]
    [string]$SegmentDirectory,

    [Parameter(Mandatory = $true)]
    [string]$ChunkDirectory,

    [Parameter(Mandatory = $true)]
    [string]$OutputPath,

    [ValidateRange(1048576, 67108864)]
    [long]$ChunkBytes = 8388608,

    [ValidateRange(1, 32)]
    [int]$Connections = 12
)

$ErrorActionPreference = 'Stop'
$prefix = Get-Item -LiteralPath $PrefixPath
$segments = @()
foreach ($path in Get-ChildItem -LiteralPath $SegmentDirectory -Filter 'segment_*.bin' -File) {
    if ($path.Name -notmatch '^segment_(\d+)_(\d+)_(\d+)\.bin$') {
        continue
    }
    $index = [int]$Matches[1]
    $start = [long]$Matches[2]
    $end = [long]$Matches[3]
    $expectedLength = $end - $start + 1
    if ($path.Length -gt $expectedLength) {
        throw "$($path.FullName) is longer than its declared range."
    }
    $segments += [pscustomobject]@{
        Index = $index
        Start = $start
        End = $end
        PrefixLength = [long]$path.Length
        PrefixPath = $path.FullName
        Chunks = @()
    }
}
$segments = @($segments | Sort-Object Index)
if (-not $segments) {
    throw 'No range segment files found.'
}
if ($segments[0].Start -ne $prefix.Length) {
    throw "First segment starts at $($segments[0].Start); prefix has $($prefix.Length) bytes."
}
for ($index = 1; $index -lt $segments.Count; $index++) {
    if ($segments[$index].Start -ne $segments[$index - 1].End + 1) {
        throw "Gap or overlap between segments $($index - 1) and $index."
    }
}
if ($segments[-1].End -ne $TotalBytes - 1) {
    throw "Last segment ends at $($segments[-1].End); expected $($TotalBytes - 1)."
}

$chunkRoot = New-Item -ItemType Directory -Force -Path $ChunkDirectory
$pending = @()
foreach ($segment in $segments) {
    $cursor = $segment.Start + $segment.PrefixLength
    while ($cursor -le $segment.End) {
        $end = [Math]::Min($segment.End, $cursor + $ChunkBytes - 1)
        $path = Join-Path $chunkRoot.FullName ("chunk_{0}_{1}.bin" -f $cursor, $end)
        $chunk = [pscustomobject]@{
            Start = $cursor
            End = $end
            Length = $end - $cursor + 1
            Path = $path
            Process = $null
        }
        $segment.Chunks += $chunk
        if (-not (Test-Path -LiteralPath $path) -or (Get-Item -LiteralPath $path).Length -ne $chunk.Length) {
            $pending += $chunk
        }
        $cursor = $end + 1
    }
}

Write-Host "Prepared $($pending.Count) missing chunks across $($segments.Count) ranges."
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
        $actualLength = (Get-Item -LiteralPath $chunk.Path).Length
        if ($actualLength -ne $chunk.Length) {
            throw "Chunk $($chunk.Start)-$($chunk.End) has $actualLength bytes; expected $($chunk.Length)."
        }
    }
    Write-Host "Verified chunks $offset through $batchEnd of $($pending.Count - 1)."
}

$outputParent = Split-Path -Parent $OutputPath
if ($outputParent) {
    New-Item -ItemType Directory -Force -Path $outputParent | Out-Null
}
$destination = [System.IO.File]::Open($OutputPath, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
try {
    $sourcePaths = @($prefix.FullName)
    foreach ($segment in $segments) {
        $sourcePaths += $segment.PrefixPath
        $sourcePaths += @($segment.Chunks | Sort-Object Start | ForEach-Object { $_.Path })
    }
    foreach ($sourcePath in $sourcePaths) {
        $source = [System.IO.File]::OpenRead($sourcePath)
        try {
            $source.CopyTo($destination)
        }
        finally {
            $source.Dispose()
        }
    }
}
finally {
    $destination.Dispose()
}

$outputLength = (Get-Item -LiteralPath $OutputPath).Length
if ($outputLength -ne $TotalBytes) {
    throw "Assembled file has $outputLength bytes; expected $TotalBytes."
}
Write-Host "Assembled $OutputPath ($outputLength bytes)."
