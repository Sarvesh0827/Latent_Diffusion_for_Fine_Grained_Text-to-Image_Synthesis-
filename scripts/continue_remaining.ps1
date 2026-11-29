# After UNet B finishes: sample demos + eval A/B/C (FID n=1000 first).
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$DataRoot = "data\cub\CUB_200_2011"
$Vae = "runs\vae\vae_ema.pt"
$Log = Join-Path $Root "runs\continue_remaining.log"
New-Item -ItemType Directory -Force -Path (Join-Path $Root "runs") | Out-Null

function Write-Log([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $Log -Value $line
    Write-Host $line
}

function Test-UnetBRunning {
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like '*train_unet*' -and $_.CommandLine -like '*unet_B*' }
    return $null -ne $procs
}

function Get-CkptStep([string]$path) {
    if (-not (Test-Path $path)) { return -1 }
    $code = "import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False); print(int(c.get('step',-1)))"
    $tmp = Join-Path $env:TEMP "read_ckpt_step2.py"
    Set-Content -Path $tmp -Value $code -Encoding UTF8
    $out = & $Python $tmp $path 2>$null
    if ($LASTEXITCODE -ne 0) { return -1 }
    try { return [int]("$out".Trim()) } catch { return -1 }
}

function Invoke-Step([string]$name, [string[]]$argv) {
    Write-Log "START $name"
    & $Python @argv 2>&1 | Tee-Object -FilePath $Log -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Log "FAIL $name exit=$LASTEXITCODE"
        throw "failed $name"
    }
    Write-Log "OK $name"
}

Write-Log "continue_remaining started"

# Wait until UNet B training is not running AND step>=200000
Write-Log "Waiting for UNet B to finish (200k)..."
while ($true) {
    $stepLast = Get-CkptStep (Join-Path $Root "runs\unet_B\unet_last.pt")
    $stepEma = Get-CkptStep (Join-Path $Root "runs\unet_B\unet_ema.pt")
    $step = [Math]::Max($stepLast, $stepEma)
    $running = Test-UnetBRunning
    Write-Log "B_step=$step running=$running"
    if (-not $running -and $step -ge 200000) { break }
    if (-not $running -and $step -ge 0 -and $step -lt 200000) {
        Write-Log "B not running and incomplete; attempting resume..."
        Invoke-Step "train_unet_B_resume" @(
            "scripts\train_unet.py",
            "--config", "configs\unet_B.yaml",
            "--data_root", $DataRoot,
            "--vae_ckpt", $Vae,
            "--latent_cache", "cache\latents",
            "--clip_cache", "cache\clip",
            "--out_dir", "runs\unet_B",
            "--resume", "auto"
        )
        continue
    }
    Start-Sleep -Seconds 180
}

Write-Log "UNet B complete. Starting samples + eval."

$prompt = "a small bird with a red crown and a black throat"
foreach ($exp in @("C", "A", "B")) {
    $ckpt = "runs\unet_$exp\unet_ema.pt"
    if (-not (Test-Path $ckpt)) { $ckpt = "runs\unet_$exp\unet_last.pt" }
    New-Item -ItemType Directory -Force -Path "samples" | Out-Null
    Invoke-Step "sample_$exp" @(
        "scripts\sample.py",
        "--config", "configs\unet_$exp.yaml",
        "--ckpt", $ckpt,
        "--vae_ckpt", $Vae,
        "--prompt", $prompt,
        "--out", "samples\demo_$exp.png"
    )
}

foreach ($exp in @("C", "A", "B")) {
    $ckpt = "runs\unet_$exp\unet_ema.pt"
    if (-not (Test-Path $ckpt)) { $ckpt = "runs\unet_$exp\unet_last.pt" }
    Invoke-Step "eval_t2i_$exp" @(
        "scripts\eval_t2i.py",
        "--config", "configs\eval.yaml",
        "--unet_config", "configs\unet_$exp.yaml",
        "--ckpt", $ckpt,
        "--vae_ckpt", $Vae,
        "--data_root", $DataRoot,
        "--out_dir", "runs\unet_$exp\eval",
        "--n_fid", "1000"
    )
}

Write-Log "ALL REMAINING WORK COMPLETE"
