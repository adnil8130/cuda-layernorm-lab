param([Parameter(Mandatory=$true)][string]$OutputDirectory, [string]$BuildDirectory)
$ErrorActionPreference = 'Stop'
$layernormRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if (!$BuildDirectory) { $BuildDirectory = Join-Path $layernormRoot 'build\benchmark-cuda-20261017' }
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$statusPath = Join-Path $OutputDirectory 'status.json'
$ncu = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2024.3.2\target\windows-desktop-win7-x64\ncu.exe'
$baselineExe = Join-Path $layernormRoot 'build\Release\layernorm_gpu.exe'
$fusedExe = Join-Path $BuildDirectory 'layernorm_cuda.exe'
$baselineHash = '1EF79251EF32E38F3D127DD96FBD2739B8FD0E25626C488F5853814A614FC6A8'
$manifest = Get-Content -LiteralPath (Join-Path $BuildDirectory 'build-manifest.json') -Raw | ConvertFrom-Json
$targets = @(
    [pscustomobject]@{ Name='baseline'; Exe=$baselineExe; Hash=$baselineHash; Filter='regex:^(average_kernel|variant_kernel|output_kernel)$'; Skip=3; Count=9; Extra=@() },
    [pscustomobject]@{ Name='fused'; Exe=$fusedExe; Hash=$manifest.ExeSHA256; Filter='regex:^layernorm_cuda_fused.*'; Skip=1; Count=3; Extra=@('--profile') }
)
$results = @()
$started = Get-Date
try {
    $principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if (!$principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Administrator token required for the existing NVIDIA performance-counter policy.' }
    foreach ($target in $targets) {
        if ((Get-FileHash -LiteralPath $target.Exe -Algorithm SHA256).Hash -ne $target.Hash) { throw "Executable hash mismatch: $($target.Name)" }
        $targetOut = Join-Path $OutputDirectory $target.Name
        New-Item -ItemType Directory -Path $targetOut -Force | Out-Null
        $reportBase = Join-Path $targetOut 'layernorm_full'
        if (Test-Path -LiteralPath ($reportBase + '.ncu-rep')) { throw "Refusing to overwrite existing report: $reportBase" }
        $profileArgs = @('--set','full','--section','SpeedOfLight_HierarchicalSingleRooflineChart',
            '--kernel-name-base','function','--filter-mode','global',
            '--kernel-name',$target.Filter,'--launch-skip',[string]$target.Skip,'--launch-count',[string]$target.Count,
            '--clock-control','base','--cache-control','all','--kill','yes','-o',$reportBase,$target.Exe) + $target.Extra
        $profileArgs | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $targetOut 'arguments.json') -Encoding utf8
        & nvidia-smi --query-gpu=name,driver_version,utilization.gpu,clocks.sm,temperature.gpu --format=csv,noheader 2>&1 |
            Set-Content -LiteralPath (Join-Path $targetOut 'gpu-before.txt') -Encoding utf8
        $ErrorActionPreference = 'Continue'
        & $ncu @profileArgs 2>&1 | Tee-Object -FilePath (Join-Path $targetOut 'ncu.log')
        $ncuExit = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        $result = [pscustomobject]@{ Name=$target.Name; ExitCode=$ncuExit; ReportCreated=(Test-Path -LiteralPath ($reportBase + '.ncu-rep')); SHA256=$target.Hash }
        $results += $result
        if ($ncuExit -ne 0 -or !$result.ReportCreated) { throw "NCU capture failed: $($target.Name), exit $ncuExit" }
    }
    [ordered]@{
        shape=@(64,1024); dtype='float32'; eps=1e-5; input='consecutive integers 1..65536'; gamma=1; beta=0
        gpu='NVIDIA GeForce RTX 3070 Ti'; ncu='2024.3.2'; clock_control='base'; cache_control='all'
        baseline_variance='FP32 centered two-pass population variance'
        fused_variance='FP32 shifted parallel Welford population variance'
        fused_threads_per_block=256; fused_blocks=64; warmup_layernorm_calls=1; captured_layernorm_calls=3
        baseline_exe_sha256=$baselineHash; fused_exe_sha256=$manifest.ExeSHA256
        comparison='Sum baseline kernel durations per LayerNorm, then take median; fused median; excludes inter-kernel gaps.'
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $OutputDirectory 'metadata.json') -Encoding utf8
    [pscustomobject]@{ ExitCode=0; Administrator=$true; StartedAt=$started.ToString('o'); FinishedAt=(Get-Date).ToString('o'); Results=$results } |
        ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $statusPath -Encoding utf8
} catch {
    [pscustomobject]@{ ExitCode=1; Error=$_.Exception.Message; StartedAt=$started.ToString('o'); FinishedAt=(Get-Date).ToString('o'); Results=$results } |
        ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $statusPath -Encoding utf8
    exit 1
}
