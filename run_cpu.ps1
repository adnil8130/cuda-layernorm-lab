param(
    [ValidateSet('Debug','Release')][string]$Configuration = 'Debug',
    [switch]$Test,
    [switch]$Random,
    [switch]$BuildOnly
)
$ErrorActionPreference = 'Stop'
if ($Test -and $Random) { throw '-Test and -Random cannot be combined.' }
$vswherePath = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$visualStudioPath = & $vswherePath -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$visualStudioPath) { throw 'Install Visual Studio C++ x64 build tools.' }
$vcvarsPath = Join-Path $visualStudioPath 'VC\Auxiliary\Build\vcvars64.bat'
$nvccPath = (Get-Command nvcc -ErrorAction Stop).Source
$outputDirectory = Join-Path $PSScriptRoot "build\$Configuration"
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
$sourcePath = if ($Test) { Join-Path $PSScriptRoot 'tests\cpu_reference_test.cu' } else { Join-Path $PSScriptRoot 'layernorm.cu' }
$exeName = if ($Test) { 'layernorm_cpu_test.exe' } else { 'layernorm_cpu.exe' }
$executablePath = Join-Path $outputDirectory $exeName
$flags = if ($Configuration -eq 'Debug') { '-O0 -g -Xcompiler /Od' } else { '-O3 -Xcompiler /O2' }
$buildCommand = '"{0}" >nul && "{1}" -arch=sm_86 -std=c++14 -Xcompiler /utf-8 {2} -I "{3}" "{4}" "{5}" -o "{6}"' -f $vcvarsPath,$nvccPath,$flags,(Join-Path $PSScriptRoot 'include'),$sourcePath,(Join-Path $PSScriptRoot 'src\utils.cu'),$executablePath
Push-Location $outputDirectory
try {
    & $env:ComSpec /d /s /c $buildCommand
    if ($LASTEXITCODE -ne 0) { throw "CPU build failed ($LASTEXITCODE)" }
    Write-Host "Built: $executablePath"
    if (!$BuildOnly) {
        if ($Random) { & $executablePath '--random' } else { & $executablePath }
        if ($LASTEXITCODE -ne 0) { throw "CPU run failed ($LASTEXITCODE)" }
    }
} finally { Pop-Location }
