param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9A-Fa-f]{64}$')][string]$ExpectedHash,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Run = '2026-12-19-round',
    [switch]$RangeOnly
)
$ErrorActionPreference='Stop'
$ncu=Join-Path $env:ProgramFiles 'NVIDIA Corporation\Nsight Compute 2024.3.2\target\windows-desktop-win7-x64\ncu.exe'
$exe=Join-Path $PSScriptRoot 'build\Release\round_study.exe'
if ((Get-FileHash -LiteralPath $exe).Hash -ne $ExpectedHash) {throw 'Binary mismatch'}
$out=Join-Path $PSScriptRoot "reports\$Run"
New-Item -Path $out -ItemType Directory -Force | Out-Null
$log=Join-Path $out $(if ($RangeOnly) {'range.log'} else {'profile.log'})
if (Test-Path $log) {throw 'Use a new Run label'}
Set-Location $out
$common=@('--cache-control','all','--clock-control','base')
$metrics='gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum'
$full=@('--profile-from-start','off','--set','full','--section','SpeedOfLight_HierarchicalSingleRooflineChart','--import-source','yes')
function Invoke-LnCapture([string]$Kind,[string]$Version,[int]$Rows,[int]$Width) {
    $name="$Version-$Rows-x-$Width-$Kind"
    $options=if ($Kind -eq 'full') {$full} else {@('--replay-mode',$Kind,'--metrics',$metrics)}
    $params=$common+$options+@('-o',$name,$exe,'profile',$Version,$Rows,$Width)
    Add-Content $log "ncu $params"
    $ErrorActionPreference='Continue'
    & $ncu @params 2>&1 | ForEach-Object { $_.ToString() } | Out-File $log -Append -Encoding default -Width 4096
    return ($LASTEXITCODE -eq 0 -and (Test-Path "$name.ncu-rep"))
}
foreach ($shape in @('64x1024','4096x1024','64x2048')) {
    $r,$n=$shape.Split('x')
    foreach ($version in @('v1','v2','final','early')) {
        if (!(Invoke-LnCapture 'range' $version $r $n)) {
            if (!(Invoke-LnCapture 'app-range' $version $r $n)) {Add-Content $log "FAILED range $version $shape"}
        }
        if (!$RangeOnly -and !(Invoke-LnCapture 'full' $version $r $n)) {Add-Content $log "FAILED full $version $shape"}
    }
}
Add-Content $log 'DONE'
if (Select-String -Path $log -Pattern '^FAILED ') {exit 1}
