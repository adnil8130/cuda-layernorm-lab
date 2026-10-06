param(
    [ValidateSet('CPU','GPU')][string]$Mode = 'GPU',
    [ValidateSet('Debug','Release')][string]$Configuration = 'Debug',
    [switch]$Test,
    [switch]$Benchmark,
    [switch]$Random,
    [switch]$BuildOnly
)
$ErrorActionPreference = 'Stop'
if ($Test -and $Random) { throw '-Test and -Random cannot be combined.' }
if ($Benchmark -and ($Test -or $Random -or $Mode -eq 'CPU')) { throw '-Benchmark uses GPU mode and cannot be combined with -Test or -Random.' }
$vswherePath = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$visualStudioPath = & $vswherePath -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$visualStudioPath) { throw 'Install Visual Studio C++ x64 build tools.' }
$vcvarsPath = Join-Path $visualStudioPath 'VC\Auxiliary\Build\vcvars64.bat'
$nvccPath = (Get-Command nvcc -ErrorAction Stop).Source
$outputDirectory = Join-Path $PSScriptRoot "build\$Configuration"
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
$modeName = $Mode.ToLowerInvariant()
$sourcePath = if ($Benchmark) { Join-Path $PSScriptRoot 'benchmark.cu' } elseif ($Test) { Join-Path $PSScriptRoot "tests\${modeName}_reference_test.cu" } else { Join-Path $PSScriptRoot 'layernorm.cu' }
$exeName = if ($Benchmark) { 'layernorm_benchmark.exe' } elseif ($Test) { "layernorm_${modeName}_test.exe" } else { "layernorm_${modeName}.exe" }
$executablePath = Join-Path $outputDirectory $exeName
$flags = if ($Configuration -eq 'Debug') { '-O0 -g -Xcompiler /Od' } else { '-O3 -lineinfo -Xcompiler /O2' }
if ($Mode -eq 'CPU') { $flags += ' -DLAYERNORM_CPU_ONLY' }
elseif ($Configuration -eq 'Debug') { $flags += ' -G' }
$buildCommand = '"{0}" >nul && "{1}" -arch=sm_86 -std=c++14 -Xcompiler /utf-8 {2} -I "{3}" "{4}" "{5}" -o "{6}"' -f $vcvarsPath,$nvccPath,$flags,(Join-Path $PSScriptRoot 'include'),$sourcePath,(Join-Path $PSScriptRoot 'src\utils.cu'),$executablePath
Push-Location $outputDirectory
try {
    & $env:ComSpec /d /s /c $buildCommand
    if ($LASTEXITCODE -ne 0) { throw "$Mode build failed ($LASTEXITCODE)" }
    Write-Host "Built: $executablePath"
    if (!$BuildOnly) {
        if ($Random) { & $executablePath '--random' } else { & $executablePath }
        if ($LASTEXITCODE -ne 0) { throw "$Mode run failed ($LASTEXITCODE)" }
    }
} finally { Pop-Location }
