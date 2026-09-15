param(
    [Parameter(Mandatory = $true)]
    [string]$Url,

    [Parameter(Mandatory = $true)]
    [long]$TotalBytes,

    [Parameter(Mandatory = $true)]
    [string]$PrefixPath,

    [Parameter(Mandatory = $true)]
    [string]$OutputPath,

    [Parameter(Mandatory = $true)]
    [string]$SegmentDirectory,

    [ValidateRange(1, 32)]
    [int]$Connections = 8
)

$ErrorActionPreference = 'Stop'

$prefix = Get-Item -LiteralPath $PrefixPath
$prefixLength = [long]$prefix.Length
if ($prefixLength -le 0 -or $prefixLength -ge $TotalBytes) {
    throw "Prefix length $prefixLength must be between 1 and $($TotalBytes - 1)."
}

$segmentRoot = New-Item -ItemType Directory -Force -Path $SegmentDirectory
$remaining = $TotalBytes - $prefixLength
$baseLength = [long][Math]::Floor($remaining / $Connections)
$extra = [long]($remaining % $Connections)
$segments = @()
$start = $prefixLength

for ($index = 0; $index -lt $Connections; $index++) {
    $length = $baseLength
    if ($index -lt $extra) {
        $length++
    }
    $end = $start + $length - 1
    $path = Join-Path $segmentRoot.FullName ("segment_{0:D2}_{1}_{2}.bin" -f $index, $start, $end)
    $segments += [pscustomobject]@{
        Index = $index
        Start = $start
        End = $end
        Length = $length
        Path = $path
        Process = $null
    }
    $start = $end + 1
}

if ($start -ne $TotalBytes) {
    throw "Internal range partition error: ended at $start, expected $TotalBytes."
}

foreach ($segment in $segments) {
    if (Test-Path -LiteralPath $segment.Path) {
        $existingLength = (Get-Item -LiteralPath $segment.Path).Length
        if ($existingLength -eq $segment.Length) {
            Write-Host "Reusing completed segment $($segment.Index): $existingLength bytes"
            continue
        }
    }

    $arguments = @(
        '-L',
        '--fail',
        '--silent',
        '--show-error',
        '--retry', '10',
        '--retry-delay', '2',
        '--retry-all-errors',
        '--range', "$($segment.Start)-$($segment.End)",
        '--output', $segment.Path,
        $Url
    )
    Write-Host "Starting segment $($segment.Index): $($segment.Start)-$($segment.End)"
    $segment.Process = Start-Process -FilePath 'curl.exe' -ArgumentList $arguments -PassThru -WindowStyle Hidden
}

foreach ($segment in $segments) {
    if ($null -ne $segment.Process) {
        $segment.Process.WaitForExit()
        if ($segment.Process.ExitCode -ne 0) {
            throw "curl failed for segment $($segment.Index) with exit code $($segment.Process.ExitCode)."
        }
    }
    $actualLength = (Get-Item -LiteralPath $segment.Path).Length
    if ($actualLength -ne $segment.Length) {
        throw "Segment $($segment.Index) has $actualLength bytes; expected $($segment.Length)."
    }
    Write-Host "Verified segment $($segment.Index): $actualLength bytes"
}

$outputParent = Split-Path -Parent $OutputPath
if ($outputParent) {
    New-Item -ItemType Directory -Force -Path $outputParent | Out-Null
}

$destination = [System.IO.File]::Open($OutputPath, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
try {
    $sourcePaths = @($PrefixPath) + @($segments | Sort-Object Index | ForEach-Object { $_.Path })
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
