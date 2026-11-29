#!/usr/bin/env python3
"""Build a single teammate-ready presentation brief PDF (no code dumps)."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT = Path(__file__).resolve().parents[1] / "docs" / "Presentation_Brief_Dual_Conditioned_Latent_Diffusion.pdf"


def styles():
    base = getSampleStyleSheet()
    s = {
        "title": ParagraphStyle(
            "T",
            parent=base["Title"],
            fontSize=18,
            leading=22,
            spaceAfter=8,
            textColor=colors.HexColor("#0f172a"),
        ),
        "sub": ParagraphStyle(
            "S",
            parent=base["Normal"],
            fontSize=11,
            leading=14,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#334155"),
            spaceAfter=16,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontSize=14,
            leading=18,
            spaceBefore=14,
            spaceAfter=8,
            textColor=colors.HexColor("#0f172a"),
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontSize=12,
            leading=15,
            spaceBefore=10,
            spaceAfter=6,
            textColor=colors.HexColor("#1e293b"),
        ),
        "body": ParagraphStyle(
            "B",
            parent=base["Normal"],
            fontSize=10,
            leading=13,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "Bu",
            parent=base["Normal"],
            fontSize=10,
            leading=13,
            leftIndent=8,
            spaceAfter=3,
        ),
        "mono": ParagraphStyle(
            "M",
            parent=base["Code"],
            fontName="Courier",
            fontSize=7.5,
            leading=9.5,
            backColor=colors.HexColor("#f8fafc"),
            borderPadding=6,
        ),
        "caption": ParagraphStyle(
            "C",
            parent=base["Normal"],
            fontSize=9,
            leading=11,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#475569"),
            spaceBefore=4,
            spaceAfter=10,
        ),
        "note": ParagraphStyle(
            "N",
            parent=base["Normal"],
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#334155"),
            spaceAfter=6,
        ),
    }
    return s


def bullets(items, style):
    return ListFlowable(
        [ListItem(Paragraph(i, style), leftIndent=12, bulletColor=colors.HexColor("#0f172a")) for i in items],
        bulletType="bullet",
        start="•",
    )


def table(data, col_widths):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("LEADING", (0, 0), (-1, -1), 11),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ]
        )
    )
    return t


def build():
    s = styles()
    story = []

    story.append(Paragraph("Dual-Conditioned Latent Diffusion for Fine-Grained Text-to-Image Synthesis on CUB-200 at 256×256", s["title"]))
    story.append(
        Paragraph(
            "Teammate Presentation Brief (single source of truth for slides)<br/>"
            "Deep Learning Final Project · From-scratch PyTorch · RTX 4090 training",
            s["sub"],
        )
    )
    story.append(
        Paragraph(
            "<b>One-sentence goal:</b> Train a text-to-image generator from scratch that produces 256×256 bird images "
            "from captions, and measure whether <b>global + local</b> text conditioning beats either pathway alone.",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>How to use this PDF:</b> Every rubric item is covered explicitly. Slide titles are suggested in bold. "
            "Do not invent claims beyond what is written here (especially: we do <i>not</i> invent VAE/LDM/Imagen dual fusion).",
            s["note"],
        )
    )

    # -------- RUBRIC MAP --------
    story.append(Paragraph("0. Rubric Map (what each slide must cover)", s["h1"]))
    story.append(
        table(
            [
                ["Rubric criterion", "Where covered in this brief", "What graders should hear"],
                [
                    "1. Domain / Problem (1 pt)",
                    "§1",
                    "Fine-grained T2I; attribute binding; 256 on one GPU; fair ablation",
                ],
                [
                    "2. Current Baseline (1 pt)",
                    "§2",
                    "GAN T2I / pixel diffusion / LDM / Imagen dual fusion + gaps",
                ],
                [
                    "3. Dataset & Metrics (1 pt)",
                    "§3",
                    "CUB-200 + Reed captions; FID/IS/CLIP/swap; lit numbers",
                ],
                [
                    "4. Approach / Novelty (1 pt)",
                    "§4–§6",
                    "From-scratch latent diffusion + matched A/B/C dual-cond study",
                ],
                [
                    "Logical flow",
                    "Whole doc order",
                    "Problem → baselines → data → method → experiments → status → demo",
                ],
            ],
            [1.6 * inch, 1.4 * inch, 3.5 * inch],
        )
    )

    # -------- 1 DOMAIN --------
    story.append(Paragraph("1. Project Domain / Problem (Rubric 1)", s["h1"]))
    story.append(Paragraph("<b>Suggested slide:</b> “Domain &amp; Problem”", s["note"]))
    story.append(
        Paragraph(
            "<b>Domain:</b> Fine-grained <b>conditional image generation</b> (text-to-image). "
            "Unlike broad “photo of a dog” generation, fine-grained generation must respect detailed part/color language.",
            s["body"],
        )
    )
    story.append(Paragraph("<b>Why CUB birds are hard</b>", s["h2"]))
    story.append(
        bullets(
            [
                "Birds of different species look very similar; a model can “cheat” by generating a generic bird.",
                "Captions contain part-level attributes: “red crown”, “black throat”, “white wing bars”.",
                "Success means those words change the correct regions, not just overall bird-ness.",
            ],
            s["bullet"],
        )
    )
    story.append(Paragraph("<b>Problems we are targeting</b>", s["h2"]))
    story.append(
        bullets(
            [
                "<b>Fine-grained attribute binding</b> — words should affect the right bird part.",
                "<b>Practical 256×256 generation on one RTX 4090</b> — full pixel-space DDPM + text is too heavy.",
                "<b>Fair comparison of text-conditioning designs</b> on a small dataset with matched compute (same UNet size, data, steps, sampling).",
            ],
            s["bullet"],
        )
    )
    story.append(
        Paragraph(
            "<b>What we are NOT trying to do:</b> beat Stable Diffusion on the open web; train on LAION/COCO as the main claim; "
            "require 512 resolution; claim inventing VAEs or latent diffusion.",
            s["body"],
        )
    )

    # -------- 2 BASELINES --------
    story.append(Paragraph("2. Current Baselines / Gaps (Rubric 2)", s["h1"]))
    story.append(Paragraph("<b>Suggested slide:</b> “Baselines &amp; Gaps”", s["note"]))
    story.append(
        table(
            [
                ["Family", "Examples", "Limitation for us"],
                ["GAN text-to-image", "StackGAN, AttnGAN, DM-GAN, DF-GAN", "Unstable training; artifacts; weaker composition control"],
                ["Pixel diffusion", "DDPM, ADM, GLIDE", "Too expensive at 256 + text on one 24GB GPU"],
                ["Latent diffusion", "LDM / Stable Diffusion", "Great idea, but often a black box / pretrained weights"],
                ["Dual text fusion", "Imagen (pooled + cross-attn)", "Exists at huge scale; not a clean CUB ablation under matched compute"],
            ],
            [1.35 * inch, 2.0 * inch, 3.15 * inch],
        )
    )
    story.append(Spacer(1, 8))
    story.append(Paragraph("<b>CUB 256 literature anchors (for comparison tables)</b>", s["h2"]))
    story.append(
        bullets(
            [
                "AttnGAN: FID 23.98, IS 4.36",
                "DF-GAN: FID 14.81, IS 5.10",
                "VQ-Diffusion: FID 10.32",
            ],
            s["bullet"],
        )
    )
    story.append(Paragraph("<b>Gaps we fill</b>", s["h2"]))
    story.append(
        bullets(
            [
                "Fully from-scratch latent text-to-image at 256 (forward, reverse, timestep, text guidance) in PyTorch.",
                "Matched A vs B vs C ablation of global / local / both conditioning with identical parameter count.",
                "Optional later (not required): bird-part attention loss using CUB landmarks.",
            ],
            s["bullet"],
        )
    )
    story.append(
        Paragraph(
            "<b>Honesty / citation stance (important for novelty slide):</b> Latent compression is LDM (Rombach et al.). "
            "Dual pooled + cross-attention fusion exists in Imagen. Our novelty is the <b>controlled CUB study + transparent from-scratch implementation</b>, "
            "not inventing VAE or dual conditioning.",
            s["body"],
        )
    )

    # -------- 3 DATASET --------
    story.append(Paragraph("3. Dataset and Evaluation Metrics (Rubric 3)", s["h1"]))
    story.append(Paragraph("<b>Suggested slide:</b> “Dataset &amp; Metrics”", s["note"]))
    story.append(Paragraph("<b>Dataset: CUB-200-2011 + Reed captions</b>", s["h2"]))
    story.append(
        bullets(
            [
                "~11,788 bird images; 200 species",
                "10 human captions per image (Reed et al. fine-grained visual descriptions)",
                "Official train/test split",
                "All train/eval at <b>256×256</b>",
            ],
            s["bullet"],
        )
    )
    story.append(Paragraph("<b>Image preprocessing (locked)</b>", s["h2"]))
    story.append(
        bullets(
            [
                "Take CUB bounding box",
                "Expand by 1.1",
                "Resize shorter side to 256",
                "Center crop to 256×256",
                "Normalize to [-1, 1]",
            ],
            s["bullet"],
        )
    )
    story.append(Paragraph("<b>Metrics</b>", s["h2"]))
    story.append(
        table(
            [
                ["Metric", "What it measures", "Why we use it"],
                ["FID ↓", "Realism / distribution match", "Standard CUB T2I number; compare to AttnGAN/DF-GAN"],
                ["IS ↑", "Sample quality/diversity proxy", "Common companion metric in older CUB papers"],
                ["CLIPScore / R-precision ↑", "Does image match the text?", "Main alignment metric for A/B/C"],
                ["Color/part swap CLIP", "Binding sensitivity", "“red crown, black throat” vs swapped colors/parts"],
                ["VAE PSNR / SSIM / LPIPS", "Reconstruction quality", "Gate before diffusion training"],
            ],
            [1.6 * inch, 2.0 * inch, 2.9 * inch],
        )
    )
    story.append(Spacer(1, 8))
    story.append(Paragraph("<b>Success bar (for presentation)</b>", s["h2"]))
    story.append(
        bullets(
            [
                "<b>Required:</b> images look like birds at 256; prompts change colors/parts; A/B/C table exists",
                "<b>Strong:</b> FID better than AttnGAN (~24)",
                "<b>Excellent:</b> FID near DF-GAN (~15) and model C beats A and B on CLIP / swap",
            ],
            s["bullet"],
        )
    )

    # -------- 4 APPROACH --------
    story.append(PageBreak())
    story.append(Paragraph("4. Our Approach / Technical Novelty (Rubric 4)", s["h1"]))
    story.append(Paragraph("<b>Suggested slides:</b> “Approach Overview”, “Architecture”, “Novelty (carefully worded)”", s["note"]))
    story.append(
        Paragraph(
            "We build a <b>latent diffusion text-to-image system from scratch in PyTorch</b>. "
            "No HuggingFace Diffusers. No pretrained Stable Diffusion UNet/VAE weights. "
            "The only allowed pretrained network is a <b>frozen CLIP ViT-B/32 text encoder</b>.",
            s["body"],
        )
    )
    story.append(Paragraph("<b>What we implement / train ourselves</b>", s["h2"]))
    story.append(
        bullets(
            [
                "Forward diffusion (cosine schedule, closed-form noisy latent)",
                "Reverse denoising UNet (ε-prediction) with DDPM/DDIM sampling",
                "Timestep conditioning via sinusoidal embedding → AdaGN (always on)",
                "Text conditioning + classifier-free guidance (p_uncond = 0.10)",
                "KL-VAE compressor (f=4), null token, losses, EMA, caches, eval scripts",
            ],
            s["bullet"],
        )
    )
    story.append(Paragraph("<b>Why latent (f=4)?</b>", s["h2"]))
    story.append(
        Paragraph(
            "Pixel-space 256 DDPM with text is too heavy for one 4090. Compressing spatially by 4× makes training practical "
            "while keeping enough detail for feathers/eyes/beaks. This is the LDM idea; we use it as the backbone, not as our invention claim.",
            s["body"],
        )
    )
    story.append(Paragraph("<b>What is novel / our contribution (say this carefully)</b>", s["h2"]))
    story.append(
        bullets(
            [
                "<b>Contribution:</b> a controlled, matched-compute A/B/C study of global vs local vs dual text conditioning on CUB-200 at 256, with a fully transparent from-scratch stack.",
                "<b>Not our invention:</b> VAE / latent diffusion (cite LDM), dual pooled+cross-attn fusion (cite Imagen).",
                "Same UNet modules for A/B/C; when local text is off, cross-attn still runs on a learned null token so parameter counts match (~81.13M).",
            ],
            s["bullet"],
        )
    )

    # -------- ARCHITECTURE --------
    story.append(Paragraph("5. Architecture (for diagrams)", s["h1"]))
    story.append(Paragraph("<b>Suggested slide:</b> full-page architecture diagram + short callouts", s["note"]))
    story.append(Paragraph("<b>End-to-end pipeline</b>", s["h2"]))
    arch = """
CAPTION (Reed) ──► Frozen CLIP ViT-B/32
                      │
          ┌───────────┴────────────┐
          ▼                        ▼
   pooled vector              token sequence
   (global path)              (local path)
          │                        │
          │                        │
256×256 RGB ──► VAE Enc (f=4) ──► z (4×64×64) ──► add noise ──► z_t
                                                      │
                                                      ▼
                         UNet εθ (~81M params)
                         • Timestep AdaGN  (ALWAYS ON)
                         • Global text → AdaGN   (B,C)
                         • Local tokens → Cross-Attn (A,C)
                                                      │
                                                      ▼
                              denoised latent ──► VAE Dec ──► 256×256 RGB
"""
    story.append(Preformatted(arch.strip("\n"), s["mono"]))
    story.append(Paragraph("Figure: Dual-conditioned latent diffusion pipeline used in this project.", s["caption"]))

    story.append(Paragraph("<b>VAE (trained by us)</b>", s["h2"]))
    story.append(
        bullets(
            [
                "Compresses 256×256×3 → latent 4×64×64 (factor f=4)",
                "~65.55M parameters",
                "Loss: L1 + 0.1 LPIPS + 1e-6 KL (PatchGAN off in v1)",
                "After training, measure latent scale σ = std(μ) and store in checkpoint",
                "Diffusion always uses z = μ / σ (never hardcode Stable Diffusion’s 0.18215)",
            ],
            s["bullet"],
        )
    )
    story.append(Paragraph("<b>UNet denoiser (trained by us; shared by A/B/C)</b>", s["h2"]))
    story.append(
        bullets(
            [
                "Operates on 64×64×4 latents",
                "Channels 128 / 256 / 384 / 512; 2 ResBlocks; ~81.13M params",
                "Self-attention at resolutions 16 and 8",
                "Cross-attention at 32 / 16 / 8",
                "Timestep AdaGN always on; EMA 0.9999; cosine T=1000; ε-MSE loss",
                "CFG during sampling; eval typically DDIM 50 steps; guidance grid {1, 3, 5, 7.5}",
            ],
            s["bullet"],
        )
    )

    # -------- EXPERIMENTS --------
    story.append(Paragraph("6. Main Research Experiment (A / B / C)", s["h1"]))
    story.append(Paragraph("<b>Suggested slide:</b> “Matched Ablation: Global vs Local vs Both”", s["note"]))
    story.append(
        Paragraph(
            "Same UNet, same VAE, same cached latents, same cached CLIP features, same step budget, same sampler. "
            "Only the text pathway flags change.",
            s["body"],
        )
    )
    story.append(
        table(
            [
                ["ID", "Global (pooled → AdaGN)", "Local (tokens → cross-attn)", "Meaning"],
                ["A", "Off", "On", "Normal cross-attention only (LDM-style baseline)"],
                ["B", "On", "Off", "Global pooled text only"],
                ["C", "On", "On", "Both together = main model"],
            ],
            [0.6 * inch, 1.8 * inch, 2.1 * inch, 2.0 * inch],
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "<b>Hypothesis:</b> C should beat A and B on text alignment (CLIP / swap) without destroying FID.",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Training order used:</b> VAE → measure σ → cache latents + CLIP → train C → train A → train B "
            "(B was paused/resumed during lab moves; final target 200k steps each).",
            s["body"],
        )
    )
    story.append(Paragraph("<b>What we built &amp; trained (concrete inventory)</b>", s["h2"]))
    story.append(
        bullets(
            [
                "<b>1× VAE</b> (~65.55M) trained on CUB train images at 256",
                "<b>3× UNets</b> A/B/C (~81.13M each, matched params) for the ablation",
                "Frozen CLIP text encoder (not trained)",
                "Latent cache + CLIP feature cache for fast UNet training",
                "Sampling + evaluation scripts (FID/CLIP/swap; demo prompt→image)",
            ],
            s["bullet"],
        )
    )

    # -------- TRAINING FACTS --------
    story.append(Paragraph("7. Training Setup &amp; Practical Facts (for Q&amp;A)", s["h1"]))
    story.append(
        bullets(
            [
                "Hardware: NVIDIA RTX 4090 24GB",
                "Framework: PyTorch + AMP fp16; gradient accumulation",
                "UNet effective batch kept matched across A/B/C",
                "VAE batch later set to 8 with grad_accum 4 (effective 32) after OOM/thrashing at batch 16",
                "Checkpoints every 2k (VAE) / 5k (UNet) with resume support (model + EMA + optimizer + step)",
                "Disk management: prune intermediate step checkpoints; keep ema/last/final",
            ],
            s["bullet"],
        )
    )

    # -------- PRESENTATION PLAN --------
    story.append(Paragraph("8. Suggested Presentation Flow (slide outline)", s["h1"]))
    story.append(
        bullets(
            [
                "<b>Slide 1 — Title:</b> Dual-Conditioned Latent Diffusion on CUB-200 (256)",
                "<b>Slide 2 — Goal:</b> one sentence + scientific question (does global+local beat either alone?)",
                "<b>Slide 3 — Domain/Problem:</b> fine-grained binding + one-GPU 256 constraint",
                "<b>Slide 4 — Baselines/Gaps:</b> GAN / pixel / LDM / Imagen table + our gap",
                "<b>Slide 5 — Dataset/Metrics:</b> CUB+Reed, preprocess, FID/CLIP/swap, success bar",
                "<b>Slide 6 — Approach:</b> from-scratch latent diffusion; what we train vs freeze",
                "<b>Slide 7 — Architecture diagram:</b> VAE ↔ latent ↔ UNet ↔ CLIP dual paths",
                "<b>Slide 8 — Experiments A/B/C:</b> matched ablation table + hypothesis",
                "<b>Slide 9 — Results table:</b> A vs B vs C (FID / CLIP / swap) — fill with final numbers",
                "<b>Slide 10 — Demo:</b> same prompt; guidance 1 vs 7.5; failure cases",
                "<b>Slide 11 — Novelty honesty:</b> cite LDM/Imagen; claim controlled CUB study + implementation",
                "<b>Slide 12 — Conclusion / next:</b> optional part-attention loss only if C already works",
            ],
            s["bullet"],
        )
    )

    # -------- DEMO / SHOW --------
    story.append(Paragraph("9. What We Will Show Live / In Slides", s["h1"]))
    story.append(
        bullets(
            [
                "Demo: type a caption → get a 256 bird image",
                "Why latent f=4 for 256 on one GPU",
                "Architecture: forward, reverse, timestep AdaGN, dual text",
                "Table comparing A vs B vs C",
                "Same prompt with guidance 1 vs 7.5",
                "Failure cases: wrong colors, missing parts",
            ],
            s["bullet"],
        )
    )

    # -------- STATUS --------
    story.append(Paragraph("10. Current Project Status (update before presenting)", s["h1"]))
    story.append(
        bullets(
            [
                "Code complete: VAE, UNet, diffusion, text conditioning, A/B/C configs, train/eval/cache scripts",
                "Shape check passed: VAE ~65.55M; UNet A=B=C ~81.13M",
                "CUB + Reed captions downloaded and verified",
                "VAE trained (80k) + σ written + latents/CLIP cached",
                "UNet C and A trained to 200k; UNet B completed/resumed to 200k",
                "Final FID/CLIP/swap numbers: fill from eval outputs under runs/unet_*/eval once available",
                "Presentation samples: fill from samples/demo_*.png once generated",
            ],
            s["bullet"],
        )
    )

    # -------- FAQ --------
    story.append(Paragraph("11. Likely Professor Questions (short answers)", s["h1"]))
    story.append(
        Paragraph(
            "<b>Q: Why not just use Diffusers / Stable Diffusion?</b><br/>"
            "A: Course asks for from-scratch understanding of diffusion pieces. We use LDM ideas but train our own VAE/UNet and run a controlled ablation.",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Q: Why CLIP pretrained?</b><br/>"
            "A: Allowed exception for a strong frozen text encoder so we can focus compute on generative training on a small fine-grained dataset.",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Q: Why three UNets?</b><br/>"
            "A: Scientific question requires matched A/B/C. Same backbone, only conditioning pathway enabled/disabled.",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Q: Did you invent dual conditioning?</b><br/>"
            "A: No. Imagen uses pooled+cross-attn. We evaluate that idea cleanly on CUB at 256 with matched compute.",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Q: Why latent not pixel?</b><br/>"
            "A: Pixel 256 + text does not fit a fair multi-day matched ablation on one 4090. Latent f=4 makes the experiment feasible.",
            s["body"],
        )
    )

    # -------- BOTTOM LINE --------
    story.append(Paragraph("12. Bottom Line (closing sentence)", s["h1"]))
    story.append(
        Paragraph(
            "We built a from-scratch 256×256 CUB text-to-image latent diffusion system and asked one clear scientific question: "
            "<b>Does combining global + local text conditioning work better than either alone?</b> "
            "That is the whole project.",
            s["body"],
        )
    )

    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "File for teammates: use this PDF as the only narrative source when building the PowerPoint. "
            "Replace placeholder result cells with the final A/B/C metrics from the eval folders.",
            s["note"],
        )
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Presentation Brief — Dual-Conditioned Latent Diffusion on CUB-200",
        author="DL Final Project Team",
    )
    doc.build(story)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
