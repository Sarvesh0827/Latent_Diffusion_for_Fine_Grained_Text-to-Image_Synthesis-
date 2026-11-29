# Reported numbers: A/B/C at the same 400k micro-steps on TEST captions, then B/C at 500k.
# Safe to re-run: finished runs are skipped.
param(
    [double]$GuidanceW = 3.0,
    [int]$DdimSteps = 50,
    [int]$NMatched = 30000,
    [int]$NExtra = 10000
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$w = $GuidanceW.ToString("0.0##", [Globalization.CultureInfo]::InvariantCulture)
New-Item -ItemType Directory -Force -Path runs\final | Out-Null

function Invoke-Eval([string]$exp, [string]$ckpt, [string]$name, [int]$n) {
    $out = "runs\final\$name"
    if (Test-Path "$out\metrics.json") { Write-Host "skip $name"; return }
    if (Test-Path "$out\generated") { Remove-Item -Recurse -Force "$out\generated" }  # partial run
    Write-Host ("[{0}] START {1} n={2}" -f (Get-Date -Format HH:mm:ss), $name, $n)
    & $Python -B scripts\eval_t2i.py --unet_config "configs\unet_$exp.yaml" --ckpt $ckpt `
        --vae_ckpt runs\vae\vae_ema.pt --data_root data\cub\CUB_200_2011 --out_dir $out `
        --n_fid $n --guidance_w $w --ddim_steps $DdimSteps --swap_seeds 64 --delete_generated *> "runs\final\$name.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED $name, see runs\final\$name.log"; return }
    $m = Get-Content "$out\metrics.json" -Raw | ConvertFrom-Json
    Write-Host ("[{0}] DONE {1}: FID={2:N2} CLIP={3:N4} R={4:N3} swap={5:N3}" -f (Get-Date -Format HH:mm:ss), $name,
        $m.fid, $m.clip_similarity, $m.clip_r_precision, $m.swap.swap_accuracy)
}

# Main model first, so the most important number exists earliest.
foreach ($exp in "C", "A", "B") { Invoke-Eval $exp "runs\unet_$exp\unet_step400000.pt" "${exp}_400k" $NMatched }
if ($NExtra -gt 0) {
    foreach ($exp in "C", "B") { Invoke-Eval $exp "runs\unet_$exp\unet_ema.pt" "${exp}_500k" $NExtra }
}
Write-Host "FINAL EVAL COMPLETE"
