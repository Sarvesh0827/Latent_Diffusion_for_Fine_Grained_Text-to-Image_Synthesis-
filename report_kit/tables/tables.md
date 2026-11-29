## table1_main_ablation

Matched comparison at 400k micro-steps on test captions (10,000 images per model; w=4, DDIM 200, clip 8). Swap accuracy uses 2,560 images per model; chance is 50%.

| Model | FID | IS (ImageNet) | CLIP sim | R-prec (%) | Swap B/32 (%) | Swap L/14 (%) |
|---|---|---|---|---|---|---|
| A (baseline, words) | 28.29 | 5.28 | 0.2914 | 8.9 | 50.9 | 50.9 |
| B (sentence) | 24.99 | 5.54 | 0.2861 | 5.1 | 53.1 | 51.1 |
| C (both) | 20.68 | 5.71 | 0.2941 | 9.1 | 53.2 | 49.8 |

## table2_published_baselines

Comparison with published CUB results. Published FID values as listed in Table 1 of the VQ-Diffusion paper (30,000 images), IS from the DF-GAN paper; ours use our preprocessing and FID code, so the comparison is approximate. IS is omitted for our models because it uses a different network.

| Method | FID | IS | Images for FID |
|---|---|---|---|
| StackGAN | 51.89 | - | 30,000 |
| AttnGAN | 23.98 | 4.36 | 30,000 |
| DM-GAN | 16.09 | - | 30,000 |
| DF-GAN | 14.81 | 5.10 | 30,000 |
| VQ-Diffusion-B | 11.94 | - | 30,000 |
| VQ-Diffusion-F (extra pretraining data) | 10.32 | - | 30,000 |
| Ours C, 400k | 20.68 | - | 10,000 |
| Ours C, 500k | 20.11 | - | 30,000 |
| Ours C, 500k, separate guidance | 19.71 | - | 10,000 |

## table3_fid_progression_modelC

How model C's FID changed. Rows differ in more than training, so do not attribute the whole drop to training.

| Stage (model C) | FID |
|---|---|
| Progress check: 200k, sampler producing noise, 1,000 images | 301.03 |
| 500k, DDIM fixed, 1,000 images | 51.16 |
| Same settings, 10,000 images, all species | 28.11 |
| Tuned: w 3->4, steps 50->200, clip 5->8 | 20.52 |
| Separate guidance (4, 6) | 19.71 |

## table4_separate_guidance_test

Model C at 500k on test captions. Strengths for separate guidance were chosen on training captions.

| Sampling | Images | FID | CLIP sim | R-prec (%) |
|---|---|---|---|---|
| Old settings (w=3, 50 steps, clip 5) | 10,000 | 28.11 | 0.2917 | 7.3 |
| Standard guidance w=4 | 10,000 | 20.52 | 0.2963 | 8.9 |
| Standard guidance w=4 | 30,000 | 20.11 | 0.2955 | 8.8 |
| Separate w_g=4, w_l=6 | 10,000 | 19.71 | 0.2988 | 10.9 |

## table5_longer_training

Longer training (not part of the matched comparison).

| Model | FID | CLIP sim | R-prec (%) |
|---|---|---|---|
| B, 500k | 26.98 | 0.2882 | 5.5 |
| C, 500k | 20.52 | 0.2963 | 8.9 |

## table6_vae

VAE reconstruction quality on the test split.

| PSNR (dB) | SSIM | LPIPS | Reconstruction FID |
|---|---|---|---|
| 24.73 | 0.884 | 0.096 | 2.78 |

## table7_clip_reference_points

Reference points for the CLIP metrics on test captions.

| Scorer | Images | CLIP sim | R-prec (%) |
|---|---|---|---|
| vit_b32 | real photos | 0.2978 | 12.0 |
| vit_b32 | model C no text | 0.2717 | 1.0 |
| vit_l14 | real photos | 0.2568 | 12.6 |
| vit_l14 | model C no text | 0.2176 | 0.8 |
| vit_b32 | model C 500k (10,000) | 0.2963 | 8.9 |

## table8_swap_intervals

Swap test: 20 prompt pairs, 64 noise seeds. 95% intervals resample whole prompt pairs.

| Scorer | Quantity | Value (%) | 95% interval (%) |
|---|---|---|---|
| vit_b32 | A | 50.9 | 49.1 to 53.2 |
| vit_b32 | B | 53.1 | 51.2 to 55.3 |
| vit_b32 | C | 53.2 | 50.4 to 56.2 |
| vit_b32 | C - A | 2.2 | 0.0 to 4.5 |
| vit_b32 | C - B | 0.0 | -2.8 to 2.9 |
| vit_l14 | A | 50.9 | 49.7 to 52.2 |
| vit_l14 | B | 51.1 | 49.7 to 52.6 |
| vit_l14 | C | 49.8 | 47.2 to 52.1 |
| vit_l14 | C - A | -1.1 | -3.5 to 1.0 |
| vit_l14 | C - B | -1.3 | -4.0 to 1.2 |
