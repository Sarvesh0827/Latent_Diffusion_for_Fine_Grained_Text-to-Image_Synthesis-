# Pick sampling settings for UNet C using TRAIN captions (test stays untouched for reporting).
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"

function Invoke-Eval([string]$name, [string]$w, [string]$steps) {
    $out = "runs\sweep\$name"
    if (Test-Path "$out\metrics.json") { Write-Host "skip $name"; return }
    if (Test-Path "$out\generated") { Remove-Item -Recurse -Force "$out\generated" }  # partial earlier attempt
    & $Python -B scripts\eval_t2i.py --unet_config configs\unet_C.yaml --ckpt runs\unet_C\unet_ema.pt `
        --vae_ckpt runs\vae\vae_ema.pt --data_root data\cub\CUB_200_2011 --out_dir $out --split train `
        --n_fid 2048 --guidance_w $w --ddim_steps $steps --swap_seeds 0 --skip_is --delete_generated *> "runs\sweep\$name.log"
    if ($LASTEXITCODE -ne 0) { throw "failed $name, see runs\sweep\$name.log" }
    $m = Get-Content "$out\metrics.json" -Raw | ConvertFrom-Json
    Write-Host ("{0}: w={1} steps={2} FID={3:N2} CLIP={4:N4} R={5:N3}" -f $name, $w, $steps, $m.fid, $m.clip_similarity, $m.clip_r_precision)
}

New-Item -ItemType Directory -Force -Path runs\sweep | Out-Null
foreach ($w in "1.0", "1.5", "2.0", "3.0", "4.0", "5.0", "7.5") { Invoke-Eval "w$w`_s50" $w "50" }

# Step count, at the guidance value with the lowest FID so far.
$best = Get-ChildItem runs\sweep\*_s50\metrics.json | ForEach-Object { Get-Content $_ -Raw | ConvertFrom-Json } |
    Sort-Object fid | Select-Object -First 1
$bw = ([double]$best.guidance_w).ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)
Write-Host "best guidance by FID: $bw"
foreach ($s in "100", "200") { Invoke-Eval "w$bw`_s$s" $bw $s }
Write-Host "SWEEP COMPLETE"
