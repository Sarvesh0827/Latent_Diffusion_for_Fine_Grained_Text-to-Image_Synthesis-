# Dual-Conditioned Latent Diffusion on CUB-200 (256×256)

**Report:** [report/Group 3.pdf](report/Group%203.pdf) · **Slides:** [docs/slides](docs/slides/)

Group 3, Department of Applied Data Intelligence, San José State University: Sarvesh Reshimwale,
Naveen Aravapalli, Poushali Deb Purkayastha, Ishan Shah, Anushka Khadatkar.

This repository does **not** contain the CUB dataset, cached features or model checkpoints (many GB).
Place them as described under *Setup* before running anything.

Text-to-image generation of birds from captions, with the diffusion system written in PyTorch.
The question: does **global + local** text conditioning beat either pathway alone?

| Model | Global (pooled CLIP → AdaGN) | Local (CLIP tokens → cross-attention) |
|---|---|---|
| A | off | on |
| B | on | off |
| C | on | on |

## Key results (test captions)

Matched comparison at 400k micro-steps, 10,000 images, guidance 4, DDIM 200 steps, clip ±8:

| Model | FID ↓ | CLIP sim ↑ | R-precision@1/100 ↑ | Swap, CLIP B/32 | Swap, CLIP L/14 |
|---|---|---|---|---|---|
| A (local) | 28.29 | 0.2914 | 8.9% | 50.9% | 50.9% |
| B (global) | 24.99 | 0.2861 | 5.1% | 53.1% | 51.1% |
| C (both) | **20.68** | **0.2941** | **9.1%** | 53.2% | 49.8% |

The swap test uses 20 prompt pairs and 2,560 images per model; chance is 50%.

Model C at 500k:

| Sampling | Images | FID ↓ | R-precision ↑ |
|---|---|---|---|
| Old settings (guidance 3, 50 steps, clip ±5) | 10,000 | 28.11 | 7.3% |
| Tuned, one guidance strength (4) | 10,000 | 20.52 | 8.9% |
| Tuned, one guidance strength (4) | 30,000 | 20.11 | 8.8% |
| Separate guidance (global 4, local 6) | 10,000 | **19.71** | **10.9%** |

**Reading:** C has the best FID at equal training and matches captions at least as well as A or B.
No model reliably binds colors to body parts.

## Separate guidance for the two text pathways

```
eps = eps_null + w_g (eps_global - eps_null) + w_l (eps_both - eps_global)
```

With `w_g == w_l` this is standard classifier-free guidance. Otherwise it needs three network calls per
step. Use `--w_global` and `--w_local` in `scripts/eval_t2i.py`. `--drop_global` and `--drop_local`
(`early`, `late`, `all`) remove one pathway during sampling for analysis. Guidance with more than one
strength has precedent (for example InstructPix2Pix).

## Core components

| Component | What it does | Code |
|---|---|---|
| Forward process | Cosine schedule (T = 1000), closed-form `x_t` | `src/diffusion/schedule.py`, `forward.py` |
| Reverse process | ε-prediction UNet; DDIM and DDPM samplers | `src/unet/`, `src/diffusion/sample.py` |
| Timestep conditioning | Sinusoidal embedding → AdaGN in every residual block | `src/unet/blocks.py` |
| Text conditioning / guidance | CLIP text features, cross-attention, classifier-free guidance | `src/unet/attention.py`, `src/text/` |

No `diffusers` library and no pretrained diffusion weights. Pretrained networks used:
CLIP ViT-B/32 **text** encoder (frozen, conditioning), VGG via LPIPS (VAE training loss and metric),
and CLIP and InceptionV3 (evaluation only).

The VAE (f = 4, 65.55M parameters) and the UNet (81.13M, identical for A, B and C) were trained for this
project. Latent diffusion is from Rombach et al. (LDM); combined pooled and cross-attention text
conditioning appears in Imagen.

## Layout

```
configs/    experiment settings        runs/      checkpoints, logs, metrics
src/        model and diffusion code   cache/     VAE latents and CLIP features
scripts/    training and evaluation    data/cub/  CUB-200-2011 images and captions
results/    tables and figures         docs/      project notes and slides
```

Large files (`data/`, `cache/`, `runs/`, `.venv/`) are not meant for version control.

## Setup

Python 3.10–3.12 and an NVIDIA GPU (developed on an RTX 4090, 24 GB).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python scripts/check_shapes.py
```

The first run downloads the CLIP, VGG and Inception weights.

Expected data and weights:

- `data/cub/CUB_200_2011/` (with `images.txt`, `images/`) and `data/cub/text/` (10 captions per image)
- `runs/vae/vae_ema.pt`: VAE weights including the latent scale σ. The UNets only work with this VAE.
- `runs/unet_{A,B,C}/unet_step400000.pt`, and `unet_ema.pt` (A at 400k; B and C at 500k)

## Use

Generate images:

```powershell
python scripts/sample.py --config configs/unet_C.yaml --ckpt runs/unet_C/unet_ema.pt `
    --vae_ckpt runs/vae/vae_ema.pt --prompt "a small bird with a red crown and a black throat" `
    --guidance_w 4 --out samples/demo.png
```

Evaluate one checkpoint (use a new `--out_dir` each time):

```powershell
python scripts/eval_t2i.py --unet_config configs/unet_C.yaml --ckpt runs/unet_C/unet_step400000.pt `
    --vae_ckpt runs/vae/vae_ema.pt --data_root data/cub/CUB_200_2011 --out_dir runs/my_eval `
    --n_fid 10000 --guidance_w 4 --ddim_steps 200 --x0_clip 8
```

Reproduce the sweep, matched evaluation, tables, figures and slides:

```powershell
.\scripts\run_sweep.ps1                       # guidance and step count (training captions)
.\scripts\run_tonight.ps1 -TrainUntil 00:00   # extra settings and test evaluation; no extra training
.\scripts\run_improvements.ps1                # swap test, references, separate guidance, 30k FID (~9 h)
python scripts/summarize_results.py           # results/RESULTS.md
python scripts/plot_training.py               # loss curves
python scripts/make_prompt_gallery.py
python scripts/build_slides.py                # docs/slides/Project_Presentation.pptx
```

`run_tonight.ps1` skips work that already has a `metrics.json`. A full evaluation takes several hours:
10,000 images at 200 DDIM steps took about 85 minutes per model on the RTX 4090.

Train from the beginning (only if retraining; this takes days):

```powershell
python scripts/download_cub.py --data_root data/cub
python scripts/train_vae.py --config configs/vae.yaml --data_root data/cub/CUB_200_2011 --out_dir runs/vae
python scripts/eval_vae.py  --config configs/vae.yaml --data_root data/cub/CUB_200_2011 --ckpt runs/vae/vae_ema.pt
python scripts/cache_latents.py --data_root data/cub/CUB_200_2011 --ckpt runs/vae/vae_ema.pt
python scripts/cache_clip.py    --data_root data/cub/CUB_200_2011
python scripts/train_unet.py --config configs/unet_C.yaml --data_root data/cub/CUB_200_2011 `
    --vae_ckpt runs/vae/vae_ema.pt --out_dir runs/unet_C
```

In `train_unet.py`, `max_steps` counts micro-batches of 8. With `grad_accum: 8`, 400,000 steps are about
50,000 weight updates.

`scripts/finetune_unet.py` (with `cache_latents_flip.py`) can continue a trained UNet with flip
augmentation into a new folder. It has not been run.

## Results

See `results/RESULTS.md` for every number and `results/figures/` for figures.

Protocol: test captions; the real reference set is all 5,794 test images; FID uses the `pytorch-fid`
InceptionV3 weights; CLIP similarity and R-precision use CLIP ViT-B/32. Sampling settings were chosen on
**training** captions with model C.

Compare A, B and C only at **400k**, where their training is equal.

### Limitations

- One training run per model.
- A, B and C use 10,000 generated images; only C was also run with the 30,000 common in published work.
  Preprocessing and FID code differ from the published baselines, so those comparisons are approximate.
- Settings tuned on model C may favor C.
- CLIP-based metrics use the same CLIP family that conditions the model.
- The color/part swap test is close to chance, so improved attribute binding is not shown.
- The Inception Score reported here uses an ImageNet network and is not comparable with CUB papers.

## Changes from the first version of the code

- `ddpm_sample`: the predicted clean latent is now clipped. Without this, the sampler produced blank images.
- `eval_t2i.py`: corrected the swapped-prompt order; seeded captions and noise so models are comparable;
  images drawn from all species; R-precision, swap accuracy and Inception Score added; FID computed with a
  symmetric eigen-solver (matches the SciPy result; the old call failed with current SciPy); EMA weights
  used by default.
- `sample.py`: loads EMA weights by default.
- Added separate global/local guidance, pathway removal and `eval_extra.py` (reference points and the
  larger swap test).
- Added `requirements.txt`, this README, and the sweep, plotting, summary and slide scripts.

The files in `docs/` other than the slides were written before training finished and are out of date
(for example, they mention 200k steps).
