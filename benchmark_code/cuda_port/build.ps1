param([string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$layernormRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if (!$OutputDirectory) { $OutputDirectory = Join-Path $layernormRoot 'build\benchmark-cuda-20261017' }
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$source = Join-Path $PSScriptRoot 'layernorm_cuda.cu'
if (!(Test-Path -LiteralPath $source)) { throw 'Missing layernorm_cuda.cu' }
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio C++ x64 tools were not found.' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$nvcc = (Get-Command nvcc -ErrorAction Stop).Source
$exe = Join-Path $OutputDirectory 'layernorm_cuda.exe'
# Configure MSVC once. --use-local-env avoids NVCC reinitializing that environment.
# Do not use NVCC -v: its diagnostic output can include process environment values.
$command = 'call "{0}" >nul && "{1}" --use-local-env -arch=sm_86 -std=c++17 -O3 -lineinfo -Xcompiler /utf-8 "{2}" -o "{3}"' -f $vcvars,$nvcc,$source,$exe
$command | Set-Content -LiteralPath (Join-Path $OutputDirectory 'build-command.txt') -Encoding utf8
Push-Location $OutputDirectory
try {
    & $env:ComSpec /d /s /c $command 2>&1 | Tee-Object -FilePath (Join-Path $OutputDirectory 'build.log')
    $buildExit = $LASTEXITCODE
    if ($buildExit -ne 0) { throw "CUDA build failed with exit code $buildExit" }
} finally { Pop-Location }
$manifest = [ordered]@{
    Exe = $exe
    ExeSHA256 = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash
    Source = $source
    SourceSHA256 = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
    Architecture = 'sm_86'
    Optimization = '-O3 -lineinfo; no --use_fast_math'
    BuiltAt = (Get-Date).ToString('o')
}
$manifest | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutputDirectory 'build-manifest.json') -Encoding utf8
Write-Output "Built $exe"
