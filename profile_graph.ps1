param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9A-Fa-f]{64}$')][string]$ExpectedHash,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Run='2026-12-19-round'
)
$ErrorActionPreference='Stop'
$ncu=Join-Path $env:ProgramFiles 'NVIDIA Corporation\Nsight Compute 2024.3.2\target\windows-desktop-win7-x64\ncu.exe'
$exe=Join-Path $PSScriptRoot 'build\Release\method_benchmark.exe'
if ((Get-FileHash -LiteralPath $exe).Hash -ne $ExpectedHash) {throw 'Binary mismatch'}
Set-Location (Join-Path $PSScriptRoot "reports\$Run")
if (Test-Path graph.log) {throw 'Use a new Run label'}
foreach ($shape in @('64x1024','4096x1024','64x2048')) {
    $r,$n=$shape.Split('x')
    foreach ($v in @('v1','v2','final','early')) {
        $params=@('--profile-from-start','off','--graph-profiling','graph','--cache-control','all',
            '--clock-control','base','--metrics','gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum',
            '-o',"$v-$r-x-$n-graph",$exe,$r,$n,'single',$v)
        Add-Content graph.log "ncu $params"
        & $ncu @params | Out-File graph.log -Width 4096 -Append -Encoding default
        if ($LASTEXITCODE -ne 0) {throw "Graph capture failed for $shape $v"}
    }
}
Add-Content graph.log 'DONE'
