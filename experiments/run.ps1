param([string[]]$Variants=@('128','256','512','1024'),[string]$Round='LN02')
$ErrorActionPreference='Stop'
$src=Split-Path $PSScriptRoot -Parent
$out=Join-Path $src "build\methods\$Round"
$log=Join-Path $PSScriptRoot $Round
New-Item -Type Directory -Force $log | Out-Null
& "$src\run.ps1" -Test -Configuration Release -BuildOnly -OutputDirectory $out
& "$src\run.ps1" -Methods -Configuration Release -BuildOnly -OutputDirectory $out
Push-Location $out
try {
 foreach ($v in $Variants) {
  $env:LN_THREADS=$v
  & .\layernorm_gpu_test.exe > "$log\test-$v.txt"
  if($LASTEXITCODE){throw "test failed $v"}
  & .\method_benchmark.exe > "$log\timing-$v.txt"
  if($LASTEXITCODE){throw "benchmark failed $v"}
  Copy-Item benchmark.csv "$log\raw-$v.csv"
  Select-String -Path "$log\timing-$v.txt" -Pattern 'parent/candidate'
 }
 Get-FileHash .\*.exe,"$src\layernorm.cu" | Select-Object Hash,@{n='File';e={Split-Path $_.Path -Leaf}} | Export-Csv "$log\hashes.csv" -NoTypeInformation
} finally { Pop-Location }

