param(
    [ValidateSet('CPU','GPU')][string]$Mode = 'GPU',
    [ValidateSet('Debug','Release')][string]$Configuration = 'Debug',
    [switch]$Test,
    [switch]$Benchmark,
    [switch]$Methods,
    [switch]$Study,
    [switch]$Random,
    [switch]$BuildOnly,
    [switch]$Baseline,
    [string]$OutputDirectory
)
$ErrorActionPreference = 'Stop'
if ($Test -and $Random) { throw '-Test and -Random cannot be combined.' }
if ($Benchmark -and ($Test -or $Random -or $Mode -eq 'CPU')) { throw '-Benchmark uses GPU mode and cannot be combined with -Test or -Random.' }
if ($Baseline -and ($Test -or $Benchmark -or $Mode -eq 'CPU')) { throw '-Baseline selects the GPU demo only; tests and benchmark compare both versions.' }
$vswherePath = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$visualStudioPath = & $vswherePath -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$visualStudioPath) { throw 'Install Visual Studio C++ x64 build tools.' }
$vcvarsPath = Join-Path $visualStudioPath 'VC\Auxiliary\Build\vcvars64.bat'
$nvccPath = (Get-Command nvcc -ErrorAction Stop).Source
if (!$OutputDirectory) { $OutputDirectory = Join-Path $PSScriptRoot "build\$Configuration" }
$outputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
$modeName = $Mode.ToLowerInvariant()
$sourcePath = if ($Methods) { Join-Path $PSScriptRoot 'method_benchmark.cu' } elseif ($Benchmark) { Join-Path $PSScriptRoot 'benchmark.cu' } elseif ($Test) { Join-Path $PSScriptRoot "tests\${modeName}_reference_test.cu" } else { Join-Path $PSScriptRoot 'layernorm.cu' }
$exeName = if ($Methods) { 'method_benchmark.exe' } elseif ($Benchmark) { 'layernorm_benchmark.exe' } elseif ($Test) { "layernorm_${modeName}_test.exe" } else { "layernorm_${modeName}.exe" }
if ($Study) {
    if ($Test -or $Random -or $Baseline -or $Methods -or $Benchmark -or $Mode -eq 'CPU') {
        throw '-Study is a standalone GPU target.'
    }
    $sourcePath = Join-Path $PSScriptRoot 'round_study.cu'
    $exeName = 'round_study.exe'
}
$executablePath = Join-Path $outputDirectory $exeName
$flags = if ($Configuration -eq 'Debug') { '-O0 -g -Xcompiler /Od' } else { '-O3 -lineinfo -Xcompiler /O2' }
if ($Methods) { $flags += ' --default-stream per-thread' }
if ($Mode -eq 'CPU') { $flags += ' -DLAYERNORM_CPU_ONLY' }
elseif ($Configuration -eq 'Debug') { $flags += ' -G' }
$buildCommand = 'call "{0}" >nul && "{1}" --use-local-env -arch=sm_86 -std=c++14 -Xcompiler /utf-8 {2} -I "{3}" "{4}" "{5}" -o "{6}"' -f $vcvarsPath,$nvccPath,$flags,(Join-Path $PSScriptRoot 'include'),$sourcePath,(Join-Path $PSScriptRoot 'src\utils.cu'),$executablePath
Push-Location $outputDirectory
try {
    & $env:ComSpec /d /s /c $buildCommand
    if ($LASTEXITCODE -ne 0) { throw "$Mode build failed ($LASTEXITCODE)" }
    Write-Host "Built: $executablePath"
    if (!$BuildOnly) {
        $runArguments = @()
        if ($Random) { $runArguments += '--random' }
        if ($Baseline) { $runArguments += '--baseline' }
        & $executablePath @runArguments
        if ($LASTEXITCODE -ne 0) { throw "$Mode run failed ($LASTEXITCODE)" }
    }
} finally { Pop-Location }
