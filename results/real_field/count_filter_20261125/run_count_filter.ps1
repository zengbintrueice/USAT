# Count-provenance ablation, re-run 2026-11-25 with the shipped build so that the
# contradiction count itself (n_contra) is written to the CSV, not just the
# deployment error.  Recipe: four masks, three seeds, both prior regimes,
# controlled build (125 m step, 81 nodes), 900 s horizon,
# offsets 0/150/200/150 m (fresh) and 400/400/500/500 m (stale).
$ErrorActionPreference = 'Stop'
# package root is three levels above this script:
# results/real_field/count_filter_20261125/
$root = $PSScriptRoot
for ($i = 0; $i -lt 3; $i++) { $root = Split-Path -Parent $root }
$out = Join-Path $root 'results\real_field\count_filter_20261125'
$py = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $py) { $py = 'py' }
Set-Location $root

foreach ($reg in @('fresh', 'stale')) {
    foreach ($variant in @('unfiltered', 'contested')) {
        $flag = if ($variant -eq 'contested') { '1' } else { '0' }
        Remove-Item Env:SCEN, Env:SEED0, Env:VMAX -ErrorAction SilentlyContinue
        $env:SCEN = 'M1,M2,M3,M4'
        $env:PRIOR_REGIME = $reg
        $env:ADD = '1'
        $env:METHODS = 'ADD'
        $env:SEED0 = '0'
        $env:ADD_CONTEST_ONLY = $flag
        $env:OUT_CSV = "$out\${variant}_$reg.csv"
        "--- $reg [$variant] ---"
        & $py experiments\run_real_field.py 3
        if ($LASTEXITCODE -ne 0) { throw "run failed: $reg/$variant" }
    }
}
"done"
