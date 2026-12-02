# Rerun both banded sweeps behind Fig. 2(d) with the archived prior regime
# (PRIOR_REGIME=stale, sigma 0.90). The 2026-11-24 rerun used fresh (0.10) and
# therefore rebuilt the GP posterior, which is what made B3 look unreproducible.
# Everything lands in this directory; no older result file is replaced.
# Detached on purpose: long sweeps die when attached to a tool session.
# package root is two levels above this script:
# results/sweep_bands_repro_20261125/
$root = $PSScriptRoot
for ($i = 0; $i -lt 2; $i++) { $root = Split-Path -Parent $root }
Set-Location $root

$env:SWEEP_REGIME = 'stale'
$env:TMP_SWEEP = 'results\sweep_bands_repro_20261125\cells'
$env:OUT_SWEEP = 'results\sweep_bands_repro_20261125\sweep_all.csv'

$py = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $py) { $py = 'py' }
& $py experiments\run_sweep_bands.py all *> results\sweep_bands_repro_20261125\run.log
"exit=$LASTEXITCODE at $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 results\sweep_bands_repro_20261125\run.log
