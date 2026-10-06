param(
    [ValidateSet('Debug','Release')][string]$Configuration = 'Debug',
    [switch]$Test,
    [switch]$Random,
    [switch]$BuildOnly
)
# Keep the previous CPU entry point; share toolchain setup with the GPU runner.
& (Join-Path $PSScriptRoot 'run.ps1') -Mode CPU @PSBoundParameters
