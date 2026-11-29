# Unattended chain: sweep -> extra sampling settings -> matched evaluation -> flip latents
# -> fine-tune C -> evaluate C_ext -> figures. Every step is re-runnable; finished work is skipped.
param(
    [string]$TrainUntil = "05:45",
    [int]$NEval = 10000,
    [int]$SweepPid = 0
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "runs\pipeline_tonight"
New-Item -ItemType Directory -Force -Path $LogDir, runs\sweep, runs\final | Out-Null
$Status = Join-Path $LogDir "status.log"
$Common = @("--vae_ckpt", "runs\vae\vae_ema.pt", "--data_root", "data\cub\CUB_200_2011")

function Write-Status([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg
    Add-Content -Path $Status -Value $line
    Write-Host $line
}

function Invoke-Py([string]$name, [string[]]$argv) {
    Write-Status "START $name"
    & $Python -B -u @argv *> (Join-Path $LogDir "$name.log")
    if ($LASTEXITCODE -ne 0) { Write-Status "FAILED $name (exit $LASTEXITCODE)"; return $false }
    Write-Status "OK $name"
    return $true
}

function Read-Metrics([string]$path) { Get-Content $path -Raw | ConvertFrom-Json }

function Format-Num([double]$x) { $x.ToString("0.0##", [Globalization.CultureInfo]::InvariantCulture) }

function Invoke-Eval([string]$exp, [string]$ckpt, [string]$out, [int]$n, [hashtable]$s, [string]$split, [int]$swapSeeds) {
    if (Test-Path "$out\metrics.json") { Write-Status "skip $out"; return }
    if (Test-Path "$out\generated") { Remove-Item -Recurse -Force "$out\generated" }  # partial earlier attempt
    $argv = @("scripts\eval_t2i.py", "--unet_config", "configs\unet_$exp.yaml", "--ckpt", $ckpt) + $Common + @(
        "--out_dir", $out, "--split", $split, "--n_fid", "$n", "--guidance_w", (Format-Num $s.w),
        "--ddim_steps", "$($s.steps)", "--ddim_eta", (Format-Num $s.eta), "--x0_clip", (Format-Num $s.clip),
        "--swap_seeds", "$swapSeeds", "--delete_generated")
    if ($split -eq "train") { $argv += "--skip_is" }
    $name = ($out -replace "[\\/]", "_")
    if (Invoke-Py $name $argv) {
        $m = Read-Metrics "$out\metrics.json"
        Write-Status ("RESULT {0}: FID={1:N2} CLIP={2:N4} R={3:N3} swap={4}" -f $out, $m.fid, $m.clip_similarity, $m.clip_r_precision, $m.swap.swap_accuracy)
    }
}

Write-Status "pipeline started"

# 1. First sweep. If one is already running in another process, wait for it.
if ($SweepPid -and (Get-Process -Id $SweepPid -ErrorAction SilentlyContinue)) {
    Write-Status "waiting for running sweep (pid $SweepPid)"
    Wait-Process -Id $SweepPid -ErrorAction SilentlyContinue
}
Write-Status "running any unfinished sweep points"
foreach ($try in 1, 2) {
    try { & (Join-Path $PSScriptRoot "run_sweep.ps1") *>> (Join-Path $LogDir "sweep.log"); break }
    catch { Write-Status "sweep attempt $try failed: $($_.Exception.Message)" }
}
$ErrorActionPreference = "Continue"
Set-Location $Root

function Get-Sweep { Get-ChildItem runs\sweep\*\metrics.json | ForEach-Object { Read-Metrics $_.FullName } }

# 2. Stochasticity (eta) and x0 clipping at the best guidance / step count.
$b = Get-Sweep | Sort-Object fid | Select-Object -First 1
if (-not $b) { $b = [pscustomobject]@{ guidance_w = 3.0; ddim_steps = 50 } }
foreach ($v in @(@(0.5, 5.0), @(1.0, 5.0), @(0.0, 3.0), @(0.0, 8.0))) {
    $s = @{ w = $b.guidance_w; steps = $b.ddim_steps; eta = $v[0]; clip = $v[1] }
    $tag = "w{0}_s{1}_eta{2}_clip{3}" -f (Format-Num $s.w), $s.steps, (Format-Num $s.eta), (Format-Num $s.clip)
    Invoke-Eval "C" "runs\unet_C\unet_ema.pt" "runs\sweep\$tag" 2048 $s "train" 0
}

# 3. Choose settings: lowest train FID, but keep 50 steps unless more steps gain over 1 FID point.
$all = @(Get-Sweep)
$best = $all | Sort-Object fid | Select-Object -First 1
$best50 = $all | Where-Object ddim_steps -eq 50 | Sort-Object fid | Select-Object -First 1
if ($best.ddim_steps -ne 50 -and ($best50.fid - $best.fid) -lt 1.0) { $best = $best50 }
if (-not $best) { $best = [pscustomobject]@{ guidance_w = 3.0; ddim_steps = 50; ddim_eta = 0.0; x0_clip = 5.0; fid = [double]::NaN } }
$S = @{ w = [double]$best.guidance_w; steps = [int]$best.ddim_steps; eta = [double]$best.ddim_eta; clip = [double]$best.x0_clip }
[ordered]@{ guidance_w = $S.w; ddim_steps = $S.steps; ddim_eta = $S.eta; x0_clip = $S.clip; train_fid_2048 = $best.fid } |
    ConvertTo-Json | Set-Content runs\sweep\chosen.json
Write-Status ("CHOSEN w={0} steps={1} eta={2} clip={3} (train FID {4:N2})" -f $S.w, $S.steps, $S.eta, $S.clip, $best.fid)

# 4. Reported results on TEST captions. Matched 400k first, then the 500k runs.
foreach ($e in "C", "A", "B") { Invoke-Eval $e "runs\unet_$e\unet_step400000.pt" "runs\final\${e}_400k" $NEval $S "test" 64 }
foreach ($e in "C", "B") { Invoke-Eval $e "runs\unet_$e\unet_ema.pt" "runs\final\${e}_500k" $NEval $S "test" 64 }
# The old default setting on C, so the effect of tuning is measured on test with the same protocol.
$D = @{ w = 3.0; steps = 50; eta = 0.0; clip = 5.0 }
if ($S.w -ne 3.0 -or $S.steps -ne 50 -or $S.eta -ne 0.0 -or $S.clip -ne 5.0) {
    Invoke-Eval "C" "runs\unet_C\unet_ema.pt" "runs\final\C_500k_default" $NEval $D "test" 64
}

# 5. Flip latents, then fine-tune C until the deadline.
$ready = Test-Path cache\latents_flip\train.pt
if (-not $ready) { $ready = Invoke-Py "cache_flip" @("scripts\cache_latents_flip.py") }
if ($ready) {
    $stop = [datetime]::ParseExact((Get-Date -Format "yyyy-MM-dd") + " $TrainUntil", "yyyy-MM-dd HH:mm", $null)
    $unix = [DateTimeOffset]::new($stop).ToUnixTimeSeconds()
    $attempt = 0
    foreach ($cfg in @(@(32, 2), @(16, 4), @(8, 8), @(8, 8))) {
        if ((Get-Date) -ge $stop.AddMinutes(-5)) { Write-Status "training window over"; break }
        $attempt++
        if (Invoke-Py "finetune_C_try$attempt" @("scripts\finetune_unet.py", "--batch_size", "$($cfg[0])", "--accum", "$($cfg[1])", "--stop_at", "$unix")) { break }
    }
}

# 6. Evaluate the extended model.
if (Test-Path runs\unet_C_ext\unet_ema.pt) { Invoke-Eval "C" "runs\unet_C_ext\unet_ema.pt" "runs\final\C_ext" $NEval $S "test" 64 }

# 7. Comparison figures.
Invoke-Py "figures" @("scripts\make_comparison.py") | Out-Null
Invoke-Py "summary" @("scripts\summarize_results.py") | Out-Null
Write-Status "PIPELINE COMPLETE"
