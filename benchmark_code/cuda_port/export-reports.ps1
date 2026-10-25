param([Parameter(Mandatory=$true)][string]$CaptureDirectory)
$ErrorActionPreference = 'Stop'
$ncu = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2024.3.2\target\windows-desktop-win7-x64\ncu.exe'
foreach ($name in @('baseline', 'fused')) {
    $directory = Join-Path $CaptureDirectory $name
    $report = Join-Path $directory 'layernorm_full.ncu-rep'
    if (!(Test-Path -LiteralPath $report)) { throw "Missing report: $report" }
    & $ncu --import $report --page raw --csv --print-units base |
        Set-Content -LiteralPath (Join-Path $directory 'metrics-raw.csv') -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "Raw CSV export failed: $name" }
    & $ncu --import $report --page details --print-units base |
        Set-Content -LiteralPath (Join-Path $directory 'details.txt') -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "Details export failed: $name" }
}
