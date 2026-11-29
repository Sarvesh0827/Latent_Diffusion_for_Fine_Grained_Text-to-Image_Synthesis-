# Extra experiments: reference points and swap test -> separate text guidance -> pathway analysis
# -> test evaluation of the chosen guidance -> 30,000-image FID. Re-runnable; finished work is skipped.
param([int]$WaitPid = 0)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "runs\pipeline_improve"
New-Item -ItemType Directory -Force -Path $LogDir, runs\dual_sweep, runs\pathway, runs\final | Out-Null
$Status = Join-Path $LogDir "status.log"

function Write-Status([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "MM-dd HH:mm:ss"), $msg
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

function Format-Num([double]$x) { $x.ToString("0.0##", [Globalization.CultureInfo]::InvariantCulture) }

function Invoke-Eval([string]$ckpt, [string]$out, [int]$n, [string]$split, [string[]]$extra) {
    if (Test-Path "$out\metrics.json") { Write-Status "skip $out"; return }
    if (Test-Path "$out\generated") { Remove-Item -Recurse -Force "$out\generated" }  # partial earlier attempt
    $argv = @("scripts\eval_t2i.py", "--unet_config", "configs\unet_C.yaml", "--ckpt", $ckpt,
        "--vae_ckpt", "runs\vae\vae_ema.pt", "--data_root", "data\cub\CUB_200_2011", "--out_dir", $out,
        "--split", $split, "--n_fid", "$n", "--swap_seeds", "0", "--delete_generated") + $extra
    if ($split -eq "train") { $argv += "--skip_is" }
    if (Invoke-Py ($out -replace "[\\/]", "_") $argv) {
        $m = Get-Content "$out\metrics.json" -Raw | ConvertFrom-Json
        Write-Status ("RESULT {0}: FID={1:N2} CLIP={2:N4} R={3:N3}" -f $out, $m.fid, $m.clip_similarity, $m.clip_r_precision)
    }
}

Write-Status "improvements started"
if ($WaitPid -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Write-Status "waiting for the earlier pipeline (pid $WaitPid)"
    Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue
}
$S = Get-Content runs\sweep\chosen.json -Raw | ConvertFrom-Json
$final = @("--guidance_w", (Format-Num $S.guidance_w), "--ddim_steps", "$($S.ddim_steps)",
    "--ddim_eta", (Format-Num $S.ddim_eta), "--x0_clip", (Format-Num $S.x0_clip))
$quick = @("--guidance_w", (Format-Num $S.guidance_w), "--ddim_steps", "50", "--ddim_eta", "0.0",
    "--x0_clip", (Format-Num $S.x0_clip))
$C = "runs\unet_C\unet_ema.pt"

# 1. Reference points and the larger swap test.
if (-not (Test-Path results\extra\references.json)) { Invoke-Py "refs" @("scripts\eval_extra.py", "refs") | Out-Null }
if (-not (Test-Path results\extra\swap_summary.json)) {
    if (-not (Invoke-Py "swap" @("scripts\eval_extra.py", "swap"))) { Invoke-Py "swap_retry" @("scripts\eval_extra.py", "swap") | Out-Null }
}

# 2. Separate guidance for the two text pathways (training captions pick the setting).
foreach ($wg in 2.0, 4.0, 6.0) {
    foreach ($wl in 2.0, 4.0, 6.0) {
        Invoke-Eval $C "runs\dual_sweep\wg$(Format-Num $wg)_wl$(Format-Num $wl)" 2048 "train" ($quick + @("--w_global", (Format-Num $wg), "--w_local", (Format-Num $wl)))
    }
}
# 3. Which denoising stage needs which pathway (training captions, standard guidance).
foreach ($path in "global", "local") {
    foreach ($stage in "early", "late", "all") {
        Invoke-Eval $C "runs\pathway\drop_${path}_$stage" 2048 "train" ($quick + @("--drop_$path", $stage))
    }
}
# 4. Test-set result for the best separate-guidance setting, only if it beats equal weights on training captions.
$runs = Get-ChildItem runs\dual_sweep\*\metrics.json | ForEach-Object { Get-Content $_.FullName -Raw | ConvertFrom-Json }
$best = $runs | Sort-Object fid | Select-Object -First 1
if ($best -and $best.w_global -ne $best.w_local) {
    Write-Status ("CHOSEN separate guidance w_global={0} w_local={1} (train FID {2:N2})" -f $best.w_global, $best.w_local, $best.fid)
    [ordered]@{ w_global = $best.w_global; w_local = $best.w_local; train_fid_2048 = $best.fid } | ConvertTo-Json | Set-Content runs\dual_sweep\chosen.json
    Invoke-Eval $C "runs\final\C_500k_dual" 10000 "test" ($final + @("--w_global", (Format-Num $best.w_global), "--w_local", (Format-Num $best.w_local)))
} else {
    Write-Status "separate guidance did not beat equal weights; no extra test run"
}

# 5. FID with 30,000 generated images, comparable in count to published work.
Invoke-Eval $C "runs\final\C_500k_30k" 30000 "test" $final

Invoke-Py "summary" @("scripts\summarize_results.py") | Out-Null
Write-Status "IMPROVEMENTS COMPLETE"
