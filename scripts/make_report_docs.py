#!/usr/bin/env python3
"""Write the teammate handover guide and the report template (Word) into report_kit/.

Run make_report_figures.py first. References are read from report_kit/references.bib.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "report_kit"
FIG = KIT / "figures"
TABLES = json.loads((KIT / "tables/tables.json").read_text(encoding="utf-8"))
GREY = RGBColor(0x66, 0x66, 0x66)


def add_table(doc, header, rows, size=8.5, widths=None):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate([header, *rows]):
        for j, value in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(value)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for run in p.runs:
                    run.font.size = Pt(size)
            if widths:
                cell.width = Inches(widths[j])
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def result_table(doc, name, size=8):
    caption, header, rows = TABLES[name]
    p = doc.add_paragraph()
    run = p.add_run(f"{name}: {caption}")
    run.italic, run.font.size = True, Pt(8.5)
    add_table(doc, header, rows, size=size)


def bullets(doc, items, style="List Bullet"):
    for item in items:
        doc.add_paragraph(item, style=style)


def figure(doc, name, caption, width=6.3):
    doc.add_picture(str(FIG / f"{name}.png"), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    run = p.add_run(f"{name}.png — {caption}")
    run.italic, run.font.size = True, Pt(8.5)


def read_bib() -> list[dict]:
    path = KIT / "references.bib"
    if not path.is_file():
        return []
    entries = []
    for kind, key, body in re.findall(r"@(\w+)\{([^,]+),(.*?)\n\}", path.read_text(encoding="utf-8"), re.S):
        fields = {}
        body = body.replace('{\\"o}', "ö").replace("{\\L}", "Ł")
        for name, value in re.findall(r"(\w+)\s*=\s*[{\"](.*?)[}\"]\s*,?\s*(?=\n\s*\w+\s*=|\Z)", body.strip(), re.S):
            fields[name.lower()] = re.sub(r"[{}\\]", "", " ".join(value.split()))
        entries.append({"type": kind, "key": key.strip(), **fields})
    return entries


def format_reference(e: dict) -> str:
    raw = e.get("author", "")
    authors = raw.split(" and ")
    names = []
    for a in authors:
        if "," in a:
            last, first = [x.strip() for x in a.split(",", 1)]
            a = f"{first} {last}"
        names.append(a.strip())
    who = ", ".join(names[:6]) + (" et al." if len(names) > 6 or "others" in names[-1:] else "")
    who = who.replace(", others et al.", " et al.")
    where = e.get("booktitle") or e.get("journal") or e.get("institution") or e.get("howpublished") or ""
    return f"{who}, “{e.get('title', e['key'])},” {where}{', ' if where else ''}{e.get('year', '')}."


# ======================================================================= handover guide
def guide() -> None:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(10.5)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.85)
        s.top_margin = s.bottom_margin = Inches(0.75)

    doc.add_heading("Group 3 — Project Handover for the Final Report", 0)
    doc.add_paragraph("For: teammates writing the report. Everything below comes from the project's code, "
                      "checkpoints and saved result files as of 29 November 2026. Figure and table names refer to "
                      "files in this kit.")

    doc.add_heading("1. What you have to submit", 1)
    bullets(doc, [
        "6 pages (double column) or 10 pages (single column), not counting references.",
        "Sections: Title, Authors, Abstract, Introduction (purpose, motivation), Related works, Method(s), "
        "Results (with images / tables / figures), Conclusions.",
        "One upload per group. File name: your group number, “Group 3”.",
    ])
    add_table(doc, ["Rubric (1 point each)", "Where to earn it", "Material in this guide"], [
        ["Domain / problem", "Introduction", "§2, §10; fig01"],
        ["Baselines, dataset, metrics, baseline performance", "Related works + start of Results",
         "§5, §6, §8; table2"],
        ["Approach / technical novelty vs baselines", "Method", "§4, §7; fig02–fig04"],
        ["Results compared with baselines using the metrics", "Results", "§8; table1–table4, fig06–fig13"],
        ["Writing skill and coherence", "Whole report", "§10 (one thread from question to answer)"],
    ], widths=[2.3, 1.7, 2.3])

    doc.add_heading("What is in this kit", 2)
    add_table(doc, ["Path", "Contents"], [
        ["Group3_Handover_Guide (.docx / .pdf)", "This document"],
        ["template/Group 3.docx", "Two-column report skeleton with headings, notes and references. Write here."],
        ["figures/", "Report figures (PNG, 300 dpi; charts also as PDF)"],
        ["tables/", "Every results table as CSV, Markdown and LaTeX"],
        ["references.bib", "Bibliography entries (see §11 before relying on them)"],
        ["code/", "Source, scripts, configs, README, results and metric files. No data or weights."],
        ["slides/", "Final presentation (PowerPoint and PDF)"],
    ], widths=[2.4, 3.9])

    doc.add_heading("2. The project in one page", 1)
    doc.add_paragraph("Task: text-to-image generation of birds at 256×256 from a caption, on CUB-200-2011. "
                      "Fine-grained: species look alike and captions name parts and colors (“red crown, black "
                      "throat”).")
    doc.add_paragraph("Question: is it better to give the generator the caption as one sentence vector (global), "
                      "as word tokens (local), or both?")
    doc.add_paragraph("Hypothesis (as presented at the progress check): C (both) beats A and B on text alignment "
                      "(CLIP score, color-swap test) without hurting FID.")
    doc.add_paragraph("Answer: PARTLY SUPPORTED. At equal training C has clearly the best FID (20.68 vs 24.99 and "
                      "28.29). CLIP similarity and R-precision are slightly above A and clearly above B. In the "
                      "color-swap test all three models are at or near chance, so better attribute binding is not "
                      "shown. Additional result: separate guidance strengths for the two text paths gave a modest "
                      "further gain without retraining.")
    figure(doc, "fig04_models_ABC", "The three models. Only the switched-on text path differs.")

    doc.add_heading("3. History (use for context, not as the report's structure)", 1)
    add_table(doc, ["Stage", "State"], [
        ["Progress check", "A, B, C at 200k micro-steps; FID 281–301 on 1,000 images. Those scores were measured "
                           "while the DDIM sampler produced noise; the progress slides report that the bug "
                           "was then fixed, with images still blurry."],
        ["After the progress check", "With the fixed DDIM (start where ᾱ ≥ 0.001, clip predicted clean latent) "
                                     "training continued: A to 400k, B and C to 500k."],
        ["Professor's feedback", "Show clearly how A, B, C differ; explain FID, CLIP aligned, CLIP swapped; name "
                                 "the baseline; explain why an image is an input (training only)."],
        ["Final work (26–29 Nov)", "DDPM sampler and evaluation fixes, sampling tuning, matched evaluation, "
                                   "larger swap test, separate guidance, pathway analysis, 30,000-image FID."],
    ], widths=[1.6, 4.7])

    doc.add_heading("4. Method (facts for the Method section)", 1)
    doc.add_heading("4.1 Pipeline", 2)
    figure(doc, "fig02_training_pipeline", "Training: image and caption in; the UNet learns to predict the noise.")
    figure(doc, "fig03_generation_pipeline", "Generation: caption only; noise is removed step by step, then decoded.")
    doc.add_heading("4.2 VAE (image compressor, trained by the team)", 2)
    bullets(doc, [
        "KL autoencoder, downsampling f = 4: 256×256×3 → 64×64×4. 65.55M parameters. Channels 128/256/512/512, "
        "2 residual blocks per stage, no attention, tanh output.",
        "Loss: L1 + 0.1 × LPIPS (pretrained VGG) + 1e-6 × KL. No adversarial (GAN) term.",
        "Training: 80,000 micro-steps, batch 8 × accumulation 4, AdamW 2e-4, EMA 0.9999, fp16, training images only.",
        "Diffusion works on z = μ / σ, σ = 2.4430 (standard deviation of encoder means on the training set).",
    ])
    doc.add_heading("4.3 Forward process", 2)
    bullets(doc, [
        "q(z_t | z_0): z_t = √ᾱ_t · z_0 + √(1 − ᾱ_t) · ε, with ε ~ N(0, I).",
        "Cosine schedule (Nichol & Dhariwal), T = 1000, s = 0.008; β clipped to [0.0001, 0.999].",
        "Loss: mean squared error between predicted and true noise, t uniform over all steps.",
    ])
    doc.add_heading("4.4 Denoising UNet (trained by the team), identical in A, B and C", 2)
    bullets(doc, [
        "81.13M parameters. Latent resolutions 64/32/16/8 with channels 128/256/384/512; 2 residual blocks per "
        "level in encoder and decoder; one skip connection per resolution level.",
        "Self-attention at 16 and 8; cross-attention at 32, 16 and 8 (and in the middle block); 8 heads; no "
        "feed-forward layer after attention; dropout 0.1.",
        "Timestep conditioning: sinusoidal embedding (128) → 2-layer MLP (512) → in every residual block "
        "h ← GroupNorm(h) · (1 + scale) + shift (AdaGN). Always on.",
        "Global text: CLIP pooled feature (token at end-of-text) → linear layer → added to the timestep embedding.",
        "Local text: 77 CLIP token features → cross-attention keys and values.",
        "Switching a path off: A does not add the sentence vector; B's cross-attention receives a learned null "
        "token. Modules exist in all three, so parameter counts match.",
        "CLIP ViT-B/32 text encoder (openai/clip-vit-base-patch32): pretrained, frozen, features cached. "
        "Not fine-tuned (checked: cached features match the public model).",
    ])
    doc.add_heading("4.5 UNet training", 2)
    add_table(doc, ["Setting", "Value"], [
        ["Data", "5,994 cached training latents (one center crop each, no augmentation); 1 of 10 captions at random"],
        ["Optimizer", "AdamW, learning rate 1e-4, no weight decay, gradient clip 1.0, fp16"],
        ["Batch", "8 per micro-step, accumulation 8 (effective 64)"],
        ["Length", "400k micro-steps ≈ 50,000 weight updates (A, B, C matched); B and C continued to 500k ≈ 62,500"],
        ["Guidance training", "caption dropped with probability 0.10"],
        ["EMA", "0.9999; the averaged weights are used for all results"],
        ["Hardware", "one NVIDIA RTX 4090 (24 GB)"],
    ], widths=[1.5, 4.8])
    doc.add_heading("4.6 Sampling and guidance", 2)
    bullets(doc, [
        "Classifier-free guidance: ε = ε_null + w · (ε_text − ε_null).",
        "Reported results: DDIM, 200 steps, η = 0, predicted clean latent clipped to ±8, w = 4. DDIM starts at "
        "the last step with ᾱ ≥ 0.001. Settings were chosen on TRAINING captions with model C.",
        "DDPM sampler is also implemented; its predicted clean latent is now clipped (before the fix it produced "
        "blank images, fig16).",
        "Separate guidance: ε = ε_null + w_g (ε_global − ε_null) + w_l (ε_both − ε_global). With w_g = w_l it "
        "equals standard guidance; otherwise three network calls per step. Best on training captions: w_g = 4, "
        "w_l = 6.",
    ])

    doc.add_heading("5. Dataset", 1)
    bullets(doc, [
        "CUB-200-2011: 11,788 images, 200 bird species, official split 5,994 train / 5,794 test.",
        "Captions: Reed et al., 10 per image.",
        "Preprocessing: bounding box enlarged ×1.1 → shorter side to 256 (bicubic) → center crop 256 → [−1, 1].",
    ])
    figure(doc, "fig01_dataset_examples", "Training images after preprocessing, with one caption each.")

    doc.add_heading("6. Evaluation metrics (explain them plainly; the professor asked)", 1)
    add_table(doc, ["Metric", "Definition used here"], [
        ["FID ↓", "Fréchet distance between InceptionV3 pool features (pytorch-fid weights) of generated images "
                  "and all 5,794 real test images. 10,000 generated (30,000 in one run). Realism and variety."],
        ["CLIP similarity ↑", "Mean cosine similarity between each image and its caption (CLIP ViT-B/32). "
                              "“CLIPScore” = 100 × max(cos, 0)."],
        ["R-precision@1/100 ↑", "Share of images whose own caption ranks first against 99 other random captions "
                                "(CLIP). Chance 1%."],
        ["CLIP aligned / swapped", "Score against the requested caption / against the same caption with two "
                                   "colors exchanged."],
        ["Swap accuracy ↑", "Share of images with aligned > swapped. 20 prompt pairs, 64 noise seeds, both "
                            "directions = 2,560 images per model; same noise within pairs and across models. "
                            "Chance 50%. Also scored with the larger ViT-L/14, which does not feed the generator. "
                            "95% intervals by resampling prompt pairs."],
        ["IS ↑", "Inception Score with an ImageNet network. NOT comparable with CUB papers (they use a "
                 "bird-trained network)."],
        ["PSNR, SSIM, LPIPS", "VAE reconstruction quality on test images."],
    ], widths=[1.6, 4.7])
    figure(doc, "fig14_clip_swap_metric_example",
           "Worked example of aligned vs swapped scores (selected: one of four seeds, head visible). “Correct” "
           "only means the scorer preferred the requested caption.")

    doc.add_heading("7. What is new, stated honestly", 1)
    bullets(doc, [
        "A controlled A/B/C comparison with identical parameters and training on a fine-grained dataset.",
        "A pathway analysis: which text path matters, and at which denoising stage.",
        "Separate guidance strengths for sentence and word conditioning. Multi-condition guidance has precedent "
        "(for example InstructPix2Pix): describe it as an application here, not an invention.",
        "NOT new: latent diffusion (LDM), combined pooled + cross-attention text conditioning (Imagen), "
        "classifier-free guidance, the cosine schedule, DDIM.",
    ])

    doc.add_heading("8. Results", 1)
    result_table(doc, "table1_main_ablation", 8)
    figure(doc, "fig07_ablation_metrics", "Main comparison. Error bars on swap accuracy are 95% intervals.")
    doc.add_paragraph("Reading: FID clearly favors C. C's text-matching lead over A is small and over B larger. "
                      "Swap accuracy: no reliable binding; C minus A is borderline on ViT-B/32 (+2.2, interval "
                      "0.0 to 4.5) and negative on ViT-L/14.")
    result_table(doc, "table2_published_baselines")
    figure(doc, "fig06_fid_vs_published", "FID against published CUB results (protocols differ).", 4.2)
    result_table(doc, "table3_fid_progression_modelC")
    result_table(doc, "table5_longer_training")
    doc.add_paragraph("Longer training did not automatically help: B got worse from 400k to 500k, C barely changed.")
    figure(doc, "fig08_sampling_sweep", "Sampling settings, training captions, 2,048 images. Clip 8 was the "
                                        "largest value tried.")
    figure(doc, "fig09_separate_guidance", "Separate guidance search (training captions).", 3.4)
    result_table(doc, "table4_separate_guidance_test")
    figure(doc, "fig10_pathway_removal", "Removing one text path during sampling (training captions). Early = "
                                         "t ≥ 500. The model was not trained with only one path removed, so this "
                                         "is a probe.")
    doc.add_paragraph("Reading: word tokens matter much more than the sentence vector; both matter mostly in the "
                      "early, noisy steps.")
    result_table(doc, "table7_clip_reference_points")
    result_table(doc, "table8_swap_intervals", 7.5)
    result_table(doc, "table6_vae")
    figure(doc, "fig15_vae_reconstruction", "VAE: original (left) and reconstruction (right).", 2.2)
    figure(doc, "fig05_training_loss", "UNet training loss, smoothed. Curves nearly overlap.")
    doc.add_heading("Qualitative figures", 2)
    figure(doc, "fig11_qualitative_ABC", "Same prompts and starting noise, first seed, not hand-picked.")
    figure(doc, "fig12_real_vs_generated_unselected", "Model C (500k): first 12 test captions, not hand-picked, "
                                                      "next to the real photo. Includes failures.", 5.6)
    figure(doc, "fig13_color_swap_selected", "SELECTED partial successes from 240 attempts per model. Say so in "
                                             "the caption. The head color can follow; wing colors do not.")
    figure(doc, "fig16_ddpm_fix_comparison", "DDPM before/after the fix and DDIM, at w = 1 (top three rows) and "
                                             "w = 3 (bottom three).", 5.0)
    figure(doc, "fig17_ddim_failure_before_fix", "DDIM output before its fix (for the history only).", 4.5)

    doc.add_heading("9. Claims: what to write and what not to write", 1)
    add_table(doc, ["Safe to write", "Do NOT write"], [
        ["Diffusion code, UNet and VAE written in PyTorch and trained by the team",
         "Everything is from scratch / no pretrained network"],
        ["CLIP text encoder pretrained and frozen; VGG in the VAE loss; CLIP and Inception for scoring",
         "We fine-tuned or trained CLIP"],
        ["C had the best FID at equal training", "C beats A and B on all metrics"],
        ["Attribute binding remains near chance", "Our model binds colors to the correct parts"],
        ["FID numerically lower than AttnGAN's published value; higher than DM-GAN's, DF-GAN's and VQ-Diffusion's",
         "We beat / match state of the art"],
        ["FID fell for several reasons (sampler fix, training, evaluation, sampling settings)",
         "Training reduced FID from 301 to 20"],
        ["Separate guidance gave a modest test gain (one seed)", "We invented a new guidance method"],
    ], widths=[3.2, 3.1])
    doc.add_heading("Limitations to include", 2)
    bullets(doc, [
        "One training run per model; about 50,000 weight updates; 5,994 images without augmentation.",
        "Main comparison uses 10,000 generated images; only C was also run with 30,000.",
        "Preprocessing and FID code differ from the published baselines, which were not re-run.",
        "Sampling settings tuned on model C may favor C.",
        "Text metrics use CLIP, the same family that conditions the model, and CLIP may judge color placement poorly.",
    ])
    doc.add_heading("Future work", 2)
    bullets(doc, ["Longer training with augmentation; a skip connection per block and feed-forward layers after "
                  "attention; part-level attention supervision with CUB keypoints (not implemented); several "
                  "training seeds."])

    doc.add_heading("10. How to write it (coherence)", 1)
    doc.add_paragraph("Keep one thread: problem (words must control parts) → question (global, local or both?) → "
                      "controlled method → measurements → answer (better image quality with both; binding still "
                      "unsolved). Open each section by saying how it serves that question.")
    add_table(doc, ["Section (6-page plan)", "Pages", "Content", "Figures / tables"], [
        ["Title, authors, abstract", "0.4", "Problem, approach, 2–3 numbers, honest verdict", "—"],
        ["1. Introduction", "0.8", "Domain, why fine-grained is hard, one-GPU constraint, question, "
                                     "contributions", "fig01"],
        ["2. Related works", "0.8", "GAN text-to-image; pixel and latent diffusion; text conditioning; gap", "—"],
        ["3. Method", "1.7", "VAE, forward process, UNet, A/B/C, training, guidance incl. separate", "fig04, "
                                                                                                        "fig02/03"],
        ["4. Results", "2.0", "Setup and metrics; main table; baselines; separate guidance; pathway; images; "
                                "failures", "table1, table2, table4; fig10, fig11, fig13"],
        ["5. Conclusions", "0.3", "Answer, limitations, future work", "—"],
    ], widths=[1.6, 0.5, 2.7, 1.5])
    doc.add_paragraph("Space is tight: six pages will not hold every figure. Prioritize fig04, table1, table2, "
                      "fig11, table4, then fig10 and fig13.")
    doc.add_heading("Related work: one line each (cite with the keys in references.bib)", 2)
    add_table(doc, ["Key", "What it contributes", "Relation to this project"], [
        ["zhang2017stackgan", "Stacked GANs for higher-resolution text-to-image", "Early CUB baseline"],
        ["xu2018attngan", "Word-level attention in a multi-stage GAN", "CUB FID 23.98, IS 4.36"],
        ["zhu2019dmgan", "Memory module to refine GAN images", "CUB FID 16.09"],
        ["tao2022dfgan", "Single-stage text-to-image GAN", "CUB FID 14.81, IS 5.10"],
        ["ho2020ddpm", "Denoising diffusion training and sampling", "Base formulation"],
        ["nichol2021improved", "Cosine schedule and other improvements", "Schedule used"],
        ["song2021ddim", "Fast non-Markovian sampling", "Sampler used"],
        ["dhariwal2021beat", "Adaptive group norm and improved UNet; classifier guidance", "AdaGN conditioning"],
        ["ho2022cfg", "Guidance without a classifier", "Guidance used"],
        ["rombach2022ldm", "Diffusion in an autoencoder latent with cross-attention", "Backbone idea; model A style"],
        ["saharia2022imagen", "Large text encoder; pooled and sequence conditioning", "Motivates model C"],
        ["nichol2022glide", "Text-guided diffusion in pixel space", "Related diffusion work"],
        ["gu2022vqdiffusion", "Diffusion over discrete image tokens", "CUB FID 11.94 (B), 10.32 (F, extra data)"],
        ["radford2021clip", "Contrastive image–text model", "Frozen text encoder and scorer"],
        ["brooks2023ip2p", "Two guidance scales for two conditions", "Precedent for separate guidance"],
    ], widths=[1.4, 2.8, 2.1])

    doc.add_heading("11. Before you submit", 1)
    bullets(doc, [
        "Authors: check the spelling of every name, including the professor's in the acknowledgment.",
        "References: open each link in references.bib and confirm the entry; its comments mark anything not "
        "verified. Cite published baseline numbers from their sources.",
        "VQ-Diffusion: 10.32 is the F variant (first trained on extra data); B scores 11.94. Seen in an HTML "
        "rendering of the paper's Table 1, not the camera-ready PDF. The final slides do not list VQ-Diffusion.",
        "Check your course's rule on AI assistance and disclose it if required. An AI assistant (Claude) made "
        "code fixes, added experiments and scripts, wrote the slides and prepared this kit.",
        "Ask the professor about pretrained CLIP and VGG if you have no confirmation.",
        "Older files in the project's docs folder are out of date (for example they say 200k steps). Do not copy them.",
    ])
    doc.add_heading("Files added or changed in the final work", 2)
    add_table(doc, ["Area", "Files"], [
        ["Changed", "src/diffusion/sample.py (DDPM clipping), scripts/eval_t2i.py, scripts/sample.py, "
                    "src/utils/ckpt.py"],
        ["Added: experiments", "src/utils/fid.py; scripts/eval_extra.py, find_swap_examples.py, run_sweep.ps1, "
                               "run_tonight.ps1, run_improvements.ps1, cache_latents_flip.py, finetune_unet.py "
                               "(never run)"],
        ["Added: figures and documents", "scripts/make_*.py, plot_training.py, summarize_results.py, "
                                         "build_slides.py, feedback_slides.py; README.md; requirements.txt"],
    ], widths=[1.6, 4.7])

    doc.add_heading("12. Questions you may be asked", 1)
    add_table(doc, ["Question", "Short answer"], [
        ["What is the input?", "Training: image and caption. Generation: caption only (plus random noise)."],
        ["What is the baseline?", "Model A (our LDM-style build). Published GANs and VQ-Diffusion give outside context."],
        ["How do A, B, C differ?", "Only which text path reaches the same UNet."],
        ["Why latent diffusion?", "64×64×4 latents make 256×256 training feasible on one GPU."],
        ["Why does color swapping fail?", "Not established. Possible causes: short training, no part supervision, "
                                          "limits of CLIP as encoder and judge."],
        ["Why did FID fall so much?", "Sampler fix, more training, fairer test and tuned sampling (table3)."],
        ["What did you train?", "VAE and three UNets. CLIP and VGG are pretrained."],
    ], widths=[2.0, 4.3])

    doc.add_heading("13. Running the code (only if needed)", 1)
    doc.add_paragraph("See code/README.md. The kit has no data or weights: they stay in the full project folder. "
                      "Report writing needs no GPU and no code runs.")
    doc.save(KIT / "Group3_Handover_Guide.docx")
    print("guide written")


# ======================================================================= report template
def columns(section, number: int) -> None:
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = section._sectPr.makeelement(qn("w:cols"), {})
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(number))
    cols.set(qn("w:space"), "360")


def template() -> None:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Times New Roman", Pt(10)
    normal.paragraph_format.space_after = Pt(4)
    for level in (1, 2):
        style = doc.styles[f"Heading {level}"]
        style.font.name, style.font.size = "Times New Roman", Pt(11 if level == 1 else 10)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before, style.paragraph_format.space_after = Pt(8), Pt(3)
    first = doc.sections[0]
    first.page_width, first.page_height = Inches(8.5), Inches(11)
    first.left_margin = first.right_margin = Inches(0.7)
    first.top_margin = first.bottom_margin = Inches(0.8)

    def centered(content, size, bold=False):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(content)
        run.font.size, run.bold = Pt(size), bold

    centered("Dual-Conditioned Latent Diffusion for Fine-Grained Text-to-Image Synthesis on CUB-200", 17, True)
    centered("Sarvesh Reshimwale, Naveen Aravapalli, Poushali Deb Purkayastha, Ishan Shah, Anushka Khadatkar", 11)
    centered("Group 3 · Department of Applied Data Intelligence, San José State University", 10)

    body = doc.add_section(WD_SECTION.CONTINUOUS)
    columns(body, 2)

    def note(*lines):
        for line in lines:
            p = doc.add_paragraph()
            run = p.add_run(f"[WRITE: {line}]")
            run.italic, run.font.size, run.font.color.rgb = True, Pt(9), GREY

    def column_figure(name, caption):
        doc.add_picture(str(FIG / f"{name}.png"), width=Inches(3.35))
        p = doc.add_paragraph()
        run = p.add_run(caption)
        run.font.size = Pt(8.5)

    def column_table(name, caption, keep):
        _, header, rows = TABLES[name]
        p = doc.add_paragraph()
        run = p.add_run(caption)
        run.font.size = Pt(8.5)
        add_table(doc, [header[i] for i in keep], [[r[i] for i in keep] for r in rows], size=7.5)

    doc.add_heading("Abstract", 1)
    note("150–200 words: fine-grained text-to-image problem; own latent diffusion system with frozen CLIP text "
         "encoder; matched A/B/C comparison; C best FID 20.68 vs 24.99 (B) and 28.29 (A) at 400k; separate "
         "guidance 20.52 → 19.71; color binding remains near chance.")
    doc.add_heading("1. Introduction", 1)
    note("Domain and motivation: captions name parts and colors; similar species; cost of 256×256 on one GPU.",
         "Question and hypothesis (C beats A and B on text alignment without hurting FID).",
         "Contributions as a short list. End with the verdict in one sentence.")
    column_figure("fig01_dataset_examples", "Fig. 1. CUB-200-2011 training images with captions.")
    doc.add_heading("2. Related Works", 1)
    note("Text-to-image GANs [StackGAN, AttnGAN, DM-GAN, DF-GAN], VQ-Diffusion, and their published CUB scores.",
         "Diffusion models: DDPM, cosine schedule, DDIM, guidance; pixel vs latent (LDM).",
         "Text conditioning: cross-attention, pooled embedding (Imagen), CLIP. State the gap.")
    doc.add_heading("3. Method", 1)
    doc.add_heading("3.1 Overview", 2)
    note("Training vs generation; what is trained and what is pretrained.")
    column_figure("fig02_training_pipeline", "Fig. 2. Training pipeline.")
    doc.add_heading("3.2 Autoencoder", 2)
    note("f = 4 KL-VAE, losses, latent scaling (guide §4.2).")
    doc.add_heading("3.3 Diffusion and UNet", 2)
    note("Forward equation, noise-prediction loss, UNet, timestep AdaGN (guide §4.3–4.5).")
    doc.add_heading("3.4 Three text-conditioning designs", 2)
    note("Define A (baseline), B, C; null token; identical parameters.")
    column_figure("fig04_models_ABC", "Fig. 3. Models A, B and C differ only in the active text path.")
    doc.add_heading("3.5 Guidance and sampling", 2)
    note("Classifier-free guidance; separate guidance equation; DDIM settings chosen on training captions.")
    doc.add_heading("4. Results", 1)
    doc.add_heading("4.1 Dataset, metrics and protocol", 2)
    note("Split, preprocessing, FID, CLIP similarity, R-precision, swap accuracy (guide §5–6).")
    doc.add_heading("4.2 Matched comparison", 2)
    column_table("table1_main_ablation",
                 "Table 1. Matched comparison at 400k (10,000 test-caption images; swap test 2,560 images, chance 50%).",
                 [0, 1, 3, 4, 5, 6])
    note("C best FID; small text-metric lead over A; swap near chance. State hypothesis verdict.")
    doc.add_heading("4.3 Comparison with published baselines", 2)
    column_table("table2_published_baselines", "Table 2. Published CUB results and ours (protocols differ).",
                 [0, 1, 2, 3])
    note("Our FID is numerically below AttnGAN and above DM-GAN, DF-GAN and VQ-Diffusion. Say the comparison is "
         "approximate and that VQ-Diffusion-F uses extra pretraining data.")
    doc.add_heading("4.4 Separate guidance and pathway analysis", 2)
    column_table("table4_separate_guidance_test", "Table 3. Model C (500k), test captions.", [0, 1, 2, 4])
    column_figure("fig09_separate_guidance", "Fig. 4. FID for separate guidance strengths (training captions).")
    note("Modest test gain; word tokens matter most, especially early (fig10).")
    doc.add_heading("4.5 Qualitative results and failures", 2)
    column_figure("fig11_qualitative_ABC", "Fig. 5. Same prompts and noise for A, B, C (first seed, not selected).")
    note("What works (overall color, texture); what fails (shape, heads, color placement). If you use fig13, "
         "write “selected examples”.")
    doc.add_heading("5. Conclusions", 1)
    note("Answer the question, give limitations (guide §9) and future work. No new results here.")
    doc.add_heading("References", 1)
    entries = read_bib()
    if entries:
        for i, e in enumerate(entries, 1):
            p = doc.add_paragraph()
            run = p.add_run(f"[{i}] {format_reference(e)}")
            run.font.size = Pt(8.5)
        note("Keep only the references you cite, renumber them, and check each against its source.")
    else:
        note("Insert references from references.bib.")
    (KIT / "template").mkdir(exist_ok=True)
    doc.save(KIT / "template/Group 3.docx")
    print("template written; references:", len(entries))


if __name__ == "__main__":
    guide()
    template()
