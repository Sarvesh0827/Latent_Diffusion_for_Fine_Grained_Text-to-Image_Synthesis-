#!/usr/bin/env python3
"""Build the progress-checkup slides (docs/slides/Project_Presentation.pptx) from the saved results.

Re-run after new evaluations: every number comes from runs/*/metrics.json and results/*.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
INK = RGBColor(0x14, 0x21, 0x3D)
PAPER = RGBColor(0xF7, 0xF5, 0xF0)
CARD = RGBColor(0xFF, 0xFD, 0xF8)
SOFT = RGBColor(0x4A, 0x55, 0x68)
ACCENT = RGBColor(0xB2, 0x4C, 0x0A)
BLUE = RGBColor(0x1F, 0x5F, 0x99)
LINE = RGBColor(0xD8, 0xD3, 0xC8)
TINT = RGBColor(0xF4, 0xDF, 0xCB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD_FONT, BODY_FONT = "Segoe UI Semibold", "Segoe UI"
W, H = 13.333, 7.5


def metrics(name: str, folder: str = "final") -> dict | None:
    path = ROOT / "runs" / folder / name / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def text(slide, x, y, w, h, content, size=18, color=INK, bold=False, font=BODY_FONT,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.1):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, side, 0)
    lines = content if isinstance(content, list) else [content]
    for i, line in enumerate(lines):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        if i:
            p.space_before = Pt(size * 0.45)
        run = p.add_run()
        run.text = line
        run.font.size, run.font.bold, run.font.name = Pt(size), bold, font
        run.font.color.rgb = color
    return box


def rect(slide, x, y, w, h, fill=CARD, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, width=1.25):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(width)
    s.shadow.inherit = False
    return s


def card(slide, x, y, w, h, title, body, highlight=False, title_size=20, body_size=15):
    rect(slide, x, y, w, h, line=ACCENT if highlight else LINE, width=2.5 if highlight else 1.25)
    text(slide, x + 0.22, y + 0.2, w - 0.44, 0.7, title, title_size, ACCENT if highlight else INK, font=HEAD_FONT)
    text(slide, x + 0.22, y + 0.92, w - 0.44, h - 1.05, body, body_size, SOFT)


def banner(slide, y, content, size=17, h=0.72):
    rect(slide, 0.75, y, W - 1.5, h, fill=INK, line=None)
    text(slide, 1.0, y, W - 2.0, h, content, size, PAPER, anchor=MSO_ANCHOR.MIDDLE)


def table(slide, x, y, widths, rows, size=15, row_h=0.46, highlight=()):
    shape = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y),
                                   Inches(sum(widths)), Inches(row_h * len(rows)))
    t = shape.table
    tbl_pr = t._tbl.tblPr
    tbl_pr.set("bandRow", "0")
    tbl_pr.set("firstRow", "0")
    for j, width in enumerate(widths):
        t.columns[j].width = Inches(width)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = INK if i == 0 else (TINT if i in highlight else CARD)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            run = p.add_run()
            run.text = str(value)
            run.font.size, run.font.name = Pt(size), HEAD_FONT if i == 0 else BODY_FONT
            run.font.bold = i in highlight
            run.font.color.rgb = PAPER if i == 0 else INK
    return shape


def new_slide(prs, title, eyebrow, notes):
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # "Title Only": keeps real slide titles
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = PAPER
    text(slide, 0.75, 0.42, 11.8, 0.3, eyebrow.upper(), 13, ACCENT, bold=True)
    ph = slide.shapes.title
    ph.left, ph.top, ph.width, ph.height = Inches(0.75), Inches(0.72), Inches(11.8), Inches(0.75)
    frame = ph.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.text = title
    p = frame.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.runs[0].font.size, p.runs[0].font.name = Pt(32), HEAD_FONT
    p.runs[0].font.color.rgb = INK
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def sample_figure(out: Path) -> Path | None:
    """Real photo | B | C for two stronger and two failed examples (hand-selected)."""
    b, c = ROOT / "runs/final/B_500k/generated", ROOT / "runs/final/C_500k/generated"
    real = ROOT / "runs/eval_real_test"
    picks = [1, 11, 2, 10]  # indices into the evaluation order
    if not all((d / f"{k:06d}.png").is_file() for d in (b, c) for k in picks) or not real.is_dir():
        return out if out.is_file() else None
    import torch

    from src.data.cub import CubDataset

    ds = CubDataset(ROOT / "data/cub/CUB_200_2011", split="test", require_captions=True)
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0)).tolist()
    cell, gap, head, foot = 256, 36, 34, 84
    canvas = Image.new("RGB", (6 * cell + gap, 2 * (cell + foot) + head), (247, 245, 240))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("segoeui.ttf", 22)
    bold = ImageFont.truetype("segoeuib.ttf", 22)
    for col in range(2):
        for j, name in enumerate(("Real photo", "B: global only", "C: global + local")):
            draw.text((col * (3 * cell + gap) + j * cell + 8, 4), name, fill=(20, 33, 61), font=bold)
    for n, k in enumerate(picks):
        rec = ds.samples[order[k]]
        x = (n % 2) * (3 * cell + gap)
        y = head + (n // 2) * (cell + foot)
        for j, path in enumerate((real / f"{rec['image_id']:05d}.png", b / f"{k:06d}.png", c / f"{k:06d}.png")):
            canvas.paste(Image.open(path).convert("RGB"), (x + j * cell, y))
        label = "Stronger:" if n < 2 else "Failure:"
        lines = [label]
        for word in rec["captions"][0].split():
            if draw.textlength(f"{lines[-1]} {word}", font=font) > 3 * cell - 20:
                lines.append("")
            lines[-1] = f"{lines[-1]} {word}".strip()
        draw.multiline_text((x + 6, y + cell + 3), "\n".join(lines[:3]), fill=(40, 40, 40), font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def picture(slide, path: Path, x, y, max_w, max_h):
    with Image.open(path) as im:
        w, h = im.size
    scale = min(max_w / w, max_h / h)
    pw, ph = w * scale, h * scale
    slide.shapes.add_picture(str(path), Inches(x + (max_w - pw) / 2), Inches(y), Inches(pw), Inches(ph))


ORDER = [  # main talk, then backup; the cover has no entry because it always stays first
    "Since the progress check",
    "The words must control",
    "Prior work and the gap",
    "Dataset and evaluation",
    "What do CLIP aligned",
    "Models A, B and C",
    "Training:",
    "Generation:",
    "The four diffusion",
    "How our approach",
    "At equal training",
    "Color swap:",
    "Separate guidance",
    "Compared with published",
    "What lowered FID",
    "Limitations and next",
    "Experiment: same network",
    "When does each kind",
    "What the images",
    "Sampling settings",
]


def reorder(prs) -> None:
    slides = list(prs.slides)
    ids = list(prs.slides._sldIdLst)
    wanted = [ids[0]]
    for start in ORDER:
        match = [i for i, sl in enumerate(slides[1:], 1) if sl.shapes.title.text_frame.text.startswith(start)]
        if len(match) != 1:
            raise SystemExit(f"slide order: expected one slide starting with {start!r}, found {len(match)}")
        wanted.append(ids[match[0]])
    if len(wanted) != len(ids):
        raise SystemExit(f"slide order lists {len(wanted)} slides but the deck has {len(ids)}")
    container = prs.slides._sldIdLst
    for item in ids:
        container.remove(item)
    for item in wanted:
        container.append(item)


def build(out: Path) -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(int(W * 914400)), Emu(int(H * 914400))
    m = {name: metrics(name) for name in
         ("A_400k", "B_400k", "C_400k", "B_500k", "C_500k", "C_500k_default", "C_500k_dual", "C_500k_30k",
          "C_ext")}
    if not all(m[k] for k in ("A_400k", "B_400k", "C_400k")):
        raise SystemExit("matched 400k results are missing in runs/final")
    a, b, c = m["A_400k"], m["B_400k"], m["C_400k"]
    dual, big30, std = m["C_500k_dual"], m["C_500k_30k"], m["C_500k"]
    if not (dual and big30 and std):
        raise SystemExit("run scripts/run_improvements.ps1 first")
    swap = json.loads((ROOT / "results/extra/swap_summary.json").read_text(encoding="utf-8"))["scorers"]
    refs = json.loads((ROOT / "results/extra/references.json").read_text(encoding="utf-8"))
    n_gen = c["n_generated"]

    # 1 cover
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = INK
    title, sub = s.placeholders[0], s.placeholders[1]
    for ph, (y, h), content, size, color, font in (
        (title, (1.9, 2.3), "Dual-conditioned latent diffusion for text-to-image synthesis", 46, PAPER, HEAD_FONT),
        (sub, (4.35, 0.9), "Fine-grained birds (CUB-200) at 256×256, built in PyTorch from scratch", 20,
         RGBColor(0xC9, 0xD3, 0xE6), BODY_FONT),
    ):
        ph.left, ph.top, ph.width, ph.height = Inches(0.9), Inches(y), Inches(11.4), Inches(h)
        ph.text_frame.word_wrap = True
        ph.text_frame.text = content
        p = ph.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        p.runs[0].font.size, p.runs[0].font.name = Pt(size), font
        p.runs[0].font.color.rgb = color
    text(s, 0.9, 0.9, 11, 0.4, "DEEP LEARNING FINAL PROJECT · FINAL PRESENTATION · GROUP 3", 14, RGBColor(0xF2, 0xA6, 0x5A), bold=True)
    text(s, 0.9, 6.3, 11, 0.4, "Anushka · Sarvesh · Poushali · Ishan · Naveen", 16, RGBColor(0xC9, 0xD3, 0xE6))
    s.notes_slide.notes_text_frame.text = (
        "Our question: when a model draws a bird from a caption, is it better to give it the sentence as one "
        "global vector, word by word, or both? We built the diffusion system ourselves in PyTorch to test that.")

    # 2 problem
    s = new_slide(prs, "The words must control the right parts of the bird", "1 · Domain and problem",
                  "Domain: fine-grained conditional image generation. CUB species look alike, so a model can cheat by "
                  "drawing a generic bird. The caption names parts and colors, and we want those words to take effect.")
    text(s, 0.75, 1.75, 11.8, 0.5, "Domain: fine-grained text-to-image generation (200 bird species that look alike)", 18, SOFT)
    for i, (t, body) in enumerate((
        ("Attribute binding", "“Red crown, black throat” must put red on the crown and black on the throat, not just make a red-and-black bird."),
        ("256×256 on one GPU", "Pixel-space diffusion with text is too expensive on a single RTX 4090, so we diffuse in a compressed 64×64×4 latent space."),
        ("Which text pathway?", "Global (sentence vector), local (word tokens), or both? We compare them with the same network, data and settings."),
    )):
        card(s, 0.75 + i * 4.0, 2.5, 3.8, 2.9, t, body, highlight=i == 2, body_size=17)
    banner(s, 5.9, "Hypothesis: C beats A and B on text alignment (CLIP score, color-swap test) without hurting "
                   "image quality (FID).", h=0.9)

    # 3 baselines
    s = new_slide(prs, "Prior work and the gap we target", "2 · Current baselines",
                  "The numbers are published results on CUB at 256 pixels, taken from the DF-GAN paper's comparison. "
                  "They use their own evaluation protocols, so comparison with ours is approximate.")
    table(s, 0.75, 1.8, [2.9, 4.5, 4.4], [
        ["Family", "Examples", "Limitation for our question"],
        ["GAN text-to-image", "StackGAN, AttnGAN, DM-GAN, DF-GAN", "Adversarial training can be unstable"],
        ["Pixel-space diffusion", "DDPM, ADM, GLIDE", "Costly at 256×256 with text on one GPU"],
        ["Latent diffusion", "LDM / Stable Diffusion", "Usually reused with pretrained weights"],
        ["Global + local text", "Imagen (pooled + cross-attention)", "Studied at very large scale"],
    ], size=15, row_h=0.5)
    text(s, 0.75, 4.6, 6.3, 0.4, "Published CUB baselines (for context)", 18, font=HEAD_FONT)
    table(s, 0.75, 5.05, [2.6, 1.7, 1.7], [
        ["Model", "FID ↓", "IS ↑"], ["AttnGAN", "23.98", "4.36"], ["DM-GAN", "16.09", "—"], ["DF-GAN", "14.81", "5.10"],
    ], size=14, row_h=0.4)
    card(s, 7.2, 4.6, 5.35, 2.05, "Our baseline: model A",
         "Our own LDM-style model (word tokens → cross-attention). B and C are matched against it: same "
         "network, data and steps.", highlight=True, body_size=15)

    # 4 data and metrics
    s = new_slide(prs, "Dataset and evaluation metrics", "2 · Dataset and evaluation metrics",
                  "Official split. Each image has ten human captions. All metrics are computed on test captions. "
                  "CLIP-based scores use the same CLIP family that conditions the model, so treat them with care.")
    for i, (big, label) in enumerate((("11,788", "bird images, 200 species (CUB-200-2011)"),
                                      ("10", "captions per image (Reed et al.)"),
                                      ("5,994 / 5,794", "official train / test split"))):
        rect(s, 0.75 + i * 4.0, 1.8, 3.8, 1.55)
        text(s, 0.95 + i * 4.0, 1.9, 3.4, 0.75, big, 34, ACCENT, font=HEAD_FONT)
        text(s, 0.95 + i * 4.0, 2.7, 3.4, 0.55, label, 14, SOFT)
    text(s, 0.75, 3.55, 11.8, 0.4, "Preprocessing: bounding box × 1.1 → short side 256 → center crop → [−1, 1]", 16, SOFT)
    table(s, 0.75, 4.1, [3.4, 8.4], [
        ["Metric", "What it measures"],
        ["FID ↓", "Distance between generated and real image statistics (realism and variety)"],
        ["CLIP similarity ↑", "Agreement between each image and its caption"],
        ["R-precision ↑", "Is the true caption ranked first among 100 candidates? (chance 1%)"],
        ["Color/part swap ↑", "Is the image closer to its prompt than to the swapped prompt? (chance 50%)"],
        ["VAE PSNR / SSIM / LPIPS", "Reconstruction quality of the image compressor"],
    ], size=15, row_h=0.45)

    # 5-6 architecture: training, then generation
    from make_diagram_preview import generation, training

    training(prs)
    generation(prs)

    # 6 diffusion core
    s = new_slide(prs, "The four diffusion components, written in PyTorch", "3 · Our approach",
                  "These four pieces are our own code, with no diffusers library and no pretrained diffusion weights. "
                  "The pretrained parts are CLIP for text, and VGG, CLIP and Inception used only for the VAE loss and "
                  "for scoring.")
    for i, (t, formula, body) in enumerate((
        ("Forward process", "z_t = √ᾱ_t · z_0 + √(1−ᾱ_t) · ε", "Closed form: jump to any noise level in one step. Cosine schedule, 1000 steps."),
        ("Reverse process", "loss = ‖ε − ε_θ(z_t, t, text)‖²", "UNet predicts the noise. DDIM and DDPM samplers, with the predicted clean latent clipped."),
        ("Timestep conditioning", "h ← GN(h) · (1 + scale) + shift", "Sinusoidal embedding → MLP → scale and shift in every residual block (AdaGN)."),
        ("Text guidance", "ε = ε_∅ + w · (ε_text − ε_∅)", "Classifier-free guidance: captions dropped 10% of the time in training; strength w at sampling."),
    )):
        x, y = 0.75 + (i % 2) * 6.0, 1.85 + (i // 2) * 2.55
        rect(s, x, y, 5.8, 2.35)
        text(s, x + 0.25, y + 0.2, 5.3, 0.4, t, 20, font=HEAD_FONT)
        text(s, x + 0.25, y + 0.75, 5.3, 0.45, formula, 18, ACCENT, font="Cambria Math")
        text(s, x + 0.25, y + 1.35, 5.3, 0.9, body, 15, SOFT)
    text(s, 0.75, 6.85, 11.8, 0.4, "Pretrained networks: frozen CLIP text encoder (generation), VGG in the VAE "
         "training loss, CLIP and Inception for scoring.", 14, SOFT)

    # gap -> approach
    s = new_slide(prs, "How our approach addresses the gaps", "3 · Approach and novelty",
                  "Our contribution is not a new architecture. Latent diffusion comes from LDM and combined global and "
                  "local text conditioning from Imagen. What we add is a transparent from-scratch implementation and a "
                  "controlled comparison on a fine-grained dataset with matched parameters and training, plus an analysis and "
                  "separate guidance for the two text pathways. Using more than one guidance strength has precedent, for "
                  "example InstructPix2Pix for image and text conditions.")
    table(s, 0.75, 1.85, [3.9, 4.9, 3.0], [
        ["Limitation of existing work", "What we do", "Did it work?"],
        ["Pixel-space diffusion is costly at 256×256", "Diffuse in a 64×64×4 latent from our own VAE",
         "Yes: trained on one GPU"],
        ["Latent diffusion usually reuses pretrained weights", "Write and train the VAE, UNet and samplers ourselves",
         "Yes: only CLIP text is pretrained for generation"],
        ["GAN training can be unstable", "Train a noise-prediction (regression) objective", "Loss fell steadily overall"],
        ["Global vs local text not isolated on CUB in our review", "A/B/C with identical parameters and 400k steps",
         "Yes: C has the best FID"],
        ["One guidance strength for all text", "Separate strengths for sentence and word text",
         "Yes: small gain on the test set"],
        ["Words must bind to the right parts", "Use sentence vector and word tokens together",
         "Not yet: swap test near chance"],
    ], size=15, row_h=0.6)
    banner(s, 6.2, "Novelty, stated carefully: a controlled study, a pathway analysis and a sampling method, not a new model family.",
           size=17, h=0.75)

    # 7 experiment
    s = new_slide(prs, "Experiment: same network, three text pathways", "Backup",
                  "All three models have the same modules and parameter count. When local text is off, cross-attention "
                  "still runs on a learned null token. The matched comparison uses the 400k checkpoints; B and C were "
                  "also trained to 500k.")
    table(s, 0.75, 1.9, [1.2, 3.6, 3.6, 3.4], [
        ["Model", "Global (pooled → AdaGN)", "Local (tokens → cross-attention)", "Meaning"],
        ["A", "Off", "On", "Our baseline (LDM style)"],
        ["B", "On", "Off", "Sentence vector only"],
        ["C", "On", "On", "Both (our main model)"],
    ], size=16, row_h=0.55, highlight=(3,))
    for i, (t, body) in enumerate((
        ("Matched", "81.13M parameters each; same VAE, cached features, effective batch 64, AdamW 1e-4, EMA 0.9999."),
        ("Training budget", "400k micro-batches of 8 ≈ 50,000 weight updates per model. B and C continued to 500k."),
        ("Compressor (VAE)", "65.55M parameters, trained 80k steps. PSNR 24.7, SSIM 0.884, LPIPS 0.096; reconstruction FID 2.8."),
    )):
        card(s, 0.75 + i * 4.0, 4.5, 3.8, 2.3, t, body, body_size=16)

    # 8 results
    best = c["fid"] < min(a["fid"], b["fid"])
    s = new_slide(prs, "At equal training, model C scores best on FID" if best else "Matched results at 400k",
                  "4 · Results",
                  "C has clearly the best FID. On caption matching it is about level with A and ahead of B. On the "
                  "color-swap test, 20 prompt pairs with 64 seeds, all models are at or near chance with both scorers, "
                  "so we do not claim better attribute binding. Each model was trained once.")

    def row(label, r):
        return [label, f"{r['fid']:.2f}", f"{r['clip_similarity']:.4f}", f"{100 * r['clip_r_precision']:.1f}%"]

    def swaps(name):
        return [f"{100 * swap[k][name]['accuracy']:.1f}%" for k in ("vit_b32", "vit_l14")]

    header = ["Model", "FID ↓", "CLIP sim ↑", "R-precision ↑ (chance 1%)"]
    table(s, 0.75, 1.8, [3.0, 1.35, 1.65, 2.25, 1.75, 1.8], [
        header + ["Swap ↑ CLIP B/32", "Swap ↑ CLIP L/14"],
        row("A  baseline (local)", a) + swaps("A_400k"), row("B  global only", b) + swaps("B_400k"),
        row("C  global + local", c) + swaps("C_400k"),
    ], size=17, row_h=0.55, highlight=(3,))
    extra = [(label, m[key]) for key, label in (("B_500k", "B, 500k"), ("C_500k", "C, 500k"),
                                                ("C_ext", "C, further trained")) if m[key]]
    if extra:
        text(s, 0.75, 4.25, 10, 0.4, "Longer training (not part of the matched comparison)", 16, font=HEAD_FONT)
        table(s, 0.75, 4.65, [3.0, 1.35, 1.65, 2.25], [header] + [row(label, r) for label, r in extra],
              size=14, row_h=0.38)
    banner(s, 6.2, f"Test captions, {n_gen:,} images per model, guidance {c['guidance_w']:g}, DDIM "
                   f"{c['ddim_steps']} steps, clip ±{c.get('x0_clip', 5):g}. Swap test: 2,560 images per model, "
                   "chance 50%. L/14 is a larger scorer that does not feed our generator.", size=15, h=0.8)

    # separate guidance
    def point(folder, name):
        return metrics(name, folder)

    s = new_slide(prs, "Separate guidance for sentence and word text", "3–4 · Our method and its result",
                  "Standard guidance uses one strength for all text. We split it: one strength for the sentence vector "
                  "and one for what the word tokens add on top. With equal strengths it reduces exactly to standard "
                  "guidance, which we checked numerically. It needs three network calls per step instead of two. The "
                  "pair was chosen on training captions. Multiple guidance strengths have precedent, for example "
                  "InstructPix2Pix. The test gain is modest and from a single seed.")
    rect(s, 0.75, 1.75, 11.8, 0.85)
    text(s, 0.95, 1.75, 11.4, 0.85, "ε = ε_∅ + w_g · (ε_global − ε_∅) + w_l · (ε_both − ε_global)", 22, ACCENT,
         font="Cambria Math", align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.75, 2.85, 5.6, 0.4, "Choosing strengths (training captions)", 18, font=HEAD_FONT)
    grid = [["w_g \\ w_l", "2", "4", "6"]]
    for wg in (2, 4, 6):
        cells = [point("dual_sweep", f"wg{wg}.0_wl{wl}.0") for wl in (2, 4, 6)]
        grid.append([str(wg)] + [f"{x['fid']:.1f}" if x else "—" for x in cells])
    shape = table(s, 0.75, 3.35, [1.7, 1.3, 1.3, 1.3], grid, size=17, row_h=0.5)
    chosen = shape.table.cell(2, 3)
    chosen.fill.fore_color.rgb = TINT
    chosen.text_frame.paragraphs[0].runs[0].font.bold = True
    text(s, 0.75, 5.45, 5.6, 0.5, "FID, 2,048 images, lower is better. Best: w_g = 4, w_l = 6.", 14, SOFT)
    text(s, 6.9, 2.85, 5.6, 0.4, "Test set, model C, 10,000 images", 18, font=HEAD_FONT)
    table(s, 6.9, 3.35, [2.15, 1.75, 1.75], [
        ["Metric", "Standard 4 / 4", "Ours 4 / 6"],
        ["FID ↓", f"{std['fid']:.2f}", f"{dual['fid']:.2f}"],
        ["CLIP sim ↑", f"{std['clip_similarity']:.4f}", f"{dual['clip_similarity']:.4f}"],
        ["R-precision ↑", f"{100 * std['clip_r_precision']:.1f}%", f"{100 * dual['clip_r_precision']:.1f}%"],
    ], size=17, row_h=0.5)
    banner(s, 6.2, "Stronger word-level guidance matched captions better and slightly improved FID, with no retraining.",
           size=17, h=0.75)

    # pathway analysis
    s = new_slide(prs, "When does each kind of text matter?", "Backup",
                  "Inside model C we replace one text input with the learned empty token during part of sampling. Early "
                  "means the noisy half of the schedule, late the cleaner half. The model was not trained with only one "
                  "input removed, so read this as a probe. Training captions, 2,048 images.")
    base4 = point("dual_sweep", "wg4.0_wl4.0")
    rows = [["Removed during sampling", "FID ↓", "R-precision ↑"],
            ["Nothing", f"{base4['fid']:.1f}", f"{100 * base4['clip_r_precision']:.1f}%"]]
    for path, label in (("global", "Sentence vector"), ("local", "Word tokens")):
        for stage, when in (("late", "late steps"), ("early", "early steps"), ("all", "all steps")):
            x = point("pathway", f"drop_{path}_{stage}")
            rows.append([f"{label}, {when}", f"{x['fid']:.1f}", f"{100 * x['clip_r_precision']:.1f}%"])
    table(s, 0.75, 1.8, [3.7, 1.5, 2.0], rows, size=16, row_h=0.5)
    card(s, 8.35, 1.8, 4.2, 4.0, "What it shows", [
        "Word tokens matter much more than the sentence vector",
        "Both matter most in the early, noisy steps",
        "Dropping the sentence vector late costs nothing here",
    ], highlight=True, body_size=17)
    r32 = refs["vit_b32"]
    banner(s, 6.2, f"Reference (test captions): R-precision is {100 * r32['model_C_no_text']['clip_r_precision']:.1f}% "
                   f"with no text, {100 * std['clip_r_precision']:.1f}% for C, and "
                   f"{100 * r32['real_photos']['clip_r_precision']:.1f}% for real photos.", size=16, h=0.75)

    # FID journey since the progress check (all model C)
    early = metrics("eval", "unet_C")
    old = metrics("eval_500k", "unet_C")
    plain = m["C_500k_default"]
    if early and old and plain:
        s = new_slide(prs, "What lowered FID since the progress check", "4 · Results: what changed",
                      f"Say: our FID fell from {early['fid']:.0f} to {dual['fid']:.1f}, but not from training alone. "
                      f"Fixing the sampler and training longer took it to {old['fid']:.0f}; we did not separate those "
                      f"two effects. Testing the same model more fairly, with 10,000 images across all species, gave "
                      f"{plain['fid']:.0f}; that is a measurement change, not a better model. Tuning the sampling and "
                      f"then separate guidance brought it to {dual['fid']:.1f} with no retraining. The sampling "
                      "settings were chosen on training captions.")
        table(s, 0.75, 1.85, [3.0, 1.3, 4.5, 3.0], [
            ["Stage (model C)", "FID ↓", "What changed", "What it means"],
            ["1. Progress check, 200k", f"{early['fid']:.1f}", "1,000 images; the sampler still produced noise",
             "Starting point"],
            ["2. 500k, sampler fixed", f"{old['fid']:.2f}", "300k more steps and the DDIM fix; 1,000 images",
             "Better model and sampler"],
            ["3. Fairer test", f"{plain['fid']:.2f}", "Same model and settings; 10,000 images, all species",
             "Measurement only"],
            ["4. Tuned sampling", f"{std['fid']:.2f}", "Guidance 3 → 4, steps 50 → 200, clip ±5 → ±8",
             "No retraining"],
            ["5. Separate guidance", f"{dual['fid']:.2f}", "Sentence strength 4, word strength 6",
             "No retraining"],
        ], size=16, row_h=0.65, highlight=(4, 5))
        banner(s, 6.1, f"FID fell from {early['fid']:.0f} to {dual['fid']:.1f}, but not from training alone: the "
                       "sampler fix, longer training, a fairer test and better sampling all contributed.",
               size=17, h=0.85)

    # comparison with published work
    ours = [(f"Ours: A, our baseline (400k)", a["fid"]), ("Ours: B, global only (400k)", b["fid"]),
            ("Ours: C, global + local (400k)", c["fid"]), ("Ours: C, 500k, 30,000 images", big30["fid"]),
            ("Ours: C, 500k, separate guidance", dual["fid"])]
    ranked = sorted([("AttnGAN (published)", 23.98), ("DM-GAN (published)", 16.09), ("DF-GAN (published)", 14.81)] + ours,
                    key=lambda r: r[1], reverse=True)
    s = new_slide(prs, "Compared with published baselines on CUB", "4 · Results: baseline comparison",
                  "Lower is better. Published numbers come from the DF-GAN paper's comparison and use their protocol, "
                  "typically 30,000 images; ours use 10,000 except one run at 30,000, with our own preprocessing and FID "
                  "code, so read this as an "
                  "approximate placement. We did not rerun the baselines. We do not compare Inception Score because "
                  "those papers use a bird-specific network and ours uses ImageNet. CLIP scores have no published "
                  "values for these baselines.")
    data = CategoryChartData()
    data.categories = [r[0] for r in ranked]
    data.add_series("FID (lower is better)", [round(r[1], 2) for r in ranked])
    chart = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.75), Inches(1.7), Inches(8.0), Inches(4.7),
                               data).chart
    chart.has_legend = False
    chart.has_title = False
    chart.font.size, chart.font.color.rgb = Pt(14), INK
    chart.value_axis.minimum_scale = 0
    chart.value_axis.maximum_scale = 33
    chart.value_axis.visible = False
    chart.value_axis.has_major_gridlines = False
    plot = chart.plots[0]
    plot.gap_width = 45
    plot.has_data_labels = True
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = "0.00", False
    series = plot.series[0]
    for i, (label, _) in enumerate(ranked):
        point = series.points[i]
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = ACCENT if label.startswith("Ours: C") else (
            RGBColor(0xDD, 0xA1, 0x78) if label.startswith("Ours") else BLUE)
    card(s, 9.1, 1.85, 3.45, 4.4, "Reading it", [
        f"With 30,000 images, C scores {big30['fid']:.2f}: ahead of AttnGAN",
        "C is behind DM-GAN and DF-GAN",
        "Protocols differ, so the placement is approximate",
    ], highlight=True, body_size=17)
    banner(s, 6.55, "FID on CUB at 256×256, lower is better. Blue: published results. Orange: ours.", size=14, h=0.5)

    # 9 samples
    fig = sample_figure(ROOT / "results/figures/slide_samples.png")
    s = new_slide(prs, "What the images look like", "Backup",
                  "Same caption and same starting noise for B and C, both at 500k. These four were hand-picked to show "
                  "two stronger cases and two failures. Heads, body shape and small marks are the usual weaknesses.")
    if fig:
        picture(s, fig, 0.5, 1.65, 12.33, 5.1)
    text(s, 0.75, 6.9, 11.8, 0.35, "Selected examples (B and C at 500k). Real photos are for reference only.", 13, SOFT)

    # 10 sampling
    sweep = [x for x in (metrics(p.parent.name, "sweep") for p in (ROOT / "runs/sweep").glob("*/metrics.json")) if x]
    s = new_slide(prs, "Sampling settings matter a lot", "Backup",
                  "We chose settings on training captions with 2,048 images, so the test set was not used for tuning. "
                  "The best clip value was the largest we tried, so a wider range might do better still.")
    base = sorted((x for x in sweep if x["ddim_steps"] == 50 and x.get("ddim_eta", 0) == 0
                   and x.get("x0_clip", 5) == 5), key=lambda x: x["guidance_w"])
    if base:
        data = CategoryChartData()
        data.categories = [f"{x['guidance_w']:g}" for x in base]
        data.add_series("FID at 50 steps (lower is better)", [round(x["fid"], 1) for x in base])
        text(s, 0.75, 1.7, 6.6, 0.4, "Model C: FID vs guidance strength w", 18, font=HEAD_FONT)
        chart = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.75), Inches(2.15), Inches(6.6),
                                   Inches(4.2), data).chart
        chart.has_legend = False
        chart.has_title = False
        chart.font.size, chart.font.color.rgb = Pt(14), INK
        chart.value_axis.minimum_scale = 25
        chart.value_axis.maximum_scale = 45
        chart.value_axis.major_gridlines.format.line.color.rgb = LINE
        series = chart.series[0]
        series.smooth = False
        series.format.line.color.rgb = BLUE
        plot = chart.plots[0]
        plot.has_data_labels = True
        plot.data_labels.position = XL_LABEL_POSITION.ABOVE
        plot.data_labels.number_format, plot.data_labels.number_format_is_linked = "0.0", False

    def pick(w, steps, eta, clip):
        for x in sweep:
            if (x["guidance_w"], x["ddim_steps"], x.get("ddim_eta", 0), x.get("x0_clip", 5)) == (w, steps, eta, clip):
                return f"{x['fid']:.1f}"
        return "—"

    table(s, 7.7, 2.15, [3.35, 1.5], [
        ["Change (w = 4, training captions)", "FID ↓"],
        ["50 steps, clip ±5", pick(4, 50, 0, 5)], ["200 steps, clip ±5", pick(4, 200, 0, 5)],
        ["200 steps, clip ±3", pick(4, 200, 0, 3)], ["200 steps, clip ±8", pick(4, 200, 0, 8)],
    ], size=15, row_h=0.46, highlight=(4,))
    d = m["C_500k_default"]
    if d and m["C_500k"]:
        banner(s, 6.5, f"Same model (C, 500k) on test captions: old settings (w=3, 50 steps, ±5) FID {d['fid']:.2f} → "
                       f"tuned FID {m['C_500k']['fid']:.2f}.", size=16, h=0.7)

    backup = len(prs.slides) - 1

    # 11 limitations
    s = new_slide(prs, "Limitations and next steps", "Wrap-up",
                  "We state what the evidence does not show. The next steps are ordered by how likely they are to help "
                  "text binding and image shape.")
    card(s, 0.75, 1.85, 5.8, 4.1, "Limitations", [
        "Color swapping is at or near chance for every model",
        "One training run per model, about 50,000 weight updates at 400k",
        f"A, B and C compared with {n_gen:,} images; only C also with 30,000",
        "Settings tuned on model C may favor C slightly",
        "Text scores come from CLIP models, which may judge color placement poorly",
    ], body_size=15)
    card(s, 6.75, 1.85, 5.8, 4.1, "Next steps", [
        "Train much longer, with flip and crop augmentation",
        "Add a skip connection per block and feed-forward layers after attention",
        "Part-level attention supervision using CUB keypoints",
        "Repeat training with several random seeds",
    ], highlight=True, body_size=17)
    banner(s, 6.25, "Hypothesis partly supported: C beats A and B on FID and slightly on CLIP score, but not clearly on "
                    "color swapping.", size=17, h=0.85)

    import feedback_slides as extra_slides

    extra_slides.since_progress(prs)
    extra_slides.metric_example(prs)
    extra_slides.abc(prs, {"A": a, "B": b, "C": c})
    extra_slides.swap_figure(prs, swap)
    reorder(prs)

    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    print("wrote", out, "slides:", len(prs.slides), "| extra runs included:", [label for label, _ in extra],
          "| old-settings comparison:", bool(d))


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/slides/Project_Presentation.pptx")
    build(ROOT / parser.parse_args().out)
