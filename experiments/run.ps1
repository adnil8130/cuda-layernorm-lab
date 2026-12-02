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
  foreach ($shape in @(@(64,1024),@(64,2048),@(4096,1024))) {
   $r,$w=$shape
   & .\method_benchmark.exe $r $w > "$log\graph-$v-$r-$w.csv"
   if($LASTEXITCODE){throw "graph failed $v"}
  }
 }
 Get-FileHash .\*.exe,"$src\layernorm.cu" | Select-Object Hash,@{n='File';e={Split-Path $_.Path -Leaf}} | Export-Csv "$log\hashes.csv" -NoTypeInformation
} finally { Pop-Location }

