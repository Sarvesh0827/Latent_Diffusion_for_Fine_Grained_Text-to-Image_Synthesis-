#!/usr/bin/env python3
"""Approach diagrams. build_slides.py uses training() and generation(); running this file writes a
separate preview deck that also holds a UML sequence-diagram alternative."""

from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_slides import ACCENT, BLUE, CARD, H, INK, LINE, PAPER, SOFT, W, new_slide, rect, text

GREY = RGBColor(0x8A, 0x93, 0xA6)
FROZEN = RGBColor(0xE8, 0xEC, 0xF3)
GLOBAL_FILL = RGBColor(0xDE, 0xEA, 0xF6)
LOCAL_FILL = RGBColor(0xF6, 0xE2, 0xD3)


def box(s, x, y, w, h, title, sub="", fill=CARD, line=INK, color=INK, dashed=False, size=15):
    shape = rect(s, x, y, w, h, fill=fill, line=line, width=1.75)
    if dashed:
        shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    lines = [title] + ([sub] if sub else [])
    frame_box = text(s, x + 0.08, y + 0.03, w - 0.16, h - 0.06, lines, size, color,
                     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0)
    paragraphs = frame_box.text_frame.paragraphs
    paragraphs[0].runs[0].font.bold = True
    for p in paragraphs[1:]:
        p.space_before = Pt(2)
        p.runs[0].font.size = Pt(size - 3)


def path(s, points, color=INK, head=True, dashed=False, width=2.0):
    """Polyline through (x, y) points with an arrow head on the last segment."""
    for i in range(len(points) - 1):
        (x1, y1), (x2, y2) = points[i], points[i + 1]
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.color.rgb = color
        c.line.width = Pt(width)
        c.shadow.inherit = False
        if dashed:
            c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        if head and i == len(points) - 2:
            ln = c.line._get_or_add_ln()
            end = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
            ln.append(end)


def label(s, x, y, w, content, size=12, color=SOFT, align=PP_ALIGN.CENTER, bold=False):
    text(s, x, y, w, 0.3, content, size, color, align=align, bold=bold)


def legend(s):
    items = [("Sentence vector (models B, C)", GLOBAL_FILL, BLUE, False),
             ("Word tokens (models A, C)", LOCAL_FILL, ACCENT, False),
             ("Pretrained, frozen", FROZEN, GREY, True),
             ("Trained by us", INK, INK, False)]
    x = 0.75
    for name, fill, line, dashed in items:
        r = rect(s, x, 6.95, 0.34, 0.24, fill=fill, line=line, width=1.5)
        if dashed:
            r.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        label(s, x + 0.44, 6.94, 2.6, name, 12, SOFT, PP_ALIGN.LEFT)
        x += 3.05


def training(prs):
    s = new_slide(prs, "Training: the input is a bird image and its caption", "3 · Our approach · training",
                  "We take a real bird photo, compress it, and add a known amount of random noise. The UNet sees the "
                  "noisy latent, the step number and the caption, and guesses the noise. The error between its guess "
                  "and the true noise updates only the UNet. The VAE was trained earlier and is frozen here. Captions are "
                  "dropped 10% of the time so guidance works later. CLIP is pretrained and frozen. Latent diffusion "
                  "comes from Rombach et al. and combined sentence and word conditioning from Imagen; we did not "
                  "invent either.")
    # image row
    box(s, 0.75, 1.9, 1.9, 1.0, "Real bird photo", "256×256")
    box(s, 3.15, 1.9, 2.0, 1.0, "VAE encoder", "trained first, then fixed", fill=INK, color=PAPER)
    box(s, 5.65, 1.9, 1.75, 1.0, "Clean latent z₀", "64×64×4")
    box(s, 8.0, 1.9, 2.2, 1.0, "Add noise", "forward process")
    box(s, 10.8, 1.9, 1.75, 1.0, "Noisy latent", "z_t")
    for a, b in ((2.65, 3.15), (5.15, 5.65), (7.4, 8.0), (10.2, 10.8)):
        path(s, [(a, 2.4), (b, 2.4)])
    box(s, 8.0, 3.35, 2.2, 0.6, "True noise ε", fill=PAPER, line=GREY, size=14)
    path(s, [(9.1, 3.35), (9.1, 2.9)])
    # text row
    box(s, 0.75, 4.75, 1.9, 1.0, "Caption", "“red crown, black throat”")
    box(s, 3.15, 4.75, 2.0, 1.0, "CLIP text encoder", "reads the words", fill=FROZEN, line=GREY, dashed=True)
    box(s, 5.65, 4.35, 1.75, 0.75, "Sentence vector", "1 per caption", fill=GLOBAL_FILL, line=BLUE, size=14)
    box(s, 5.65, 5.4, 1.75, 0.75, "Word tokens", "77 per caption", fill=LOCAL_FILL, line=ACCENT, size=14)
    path(s, [(2.65, 5.25), (3.15, 5.25)])
    path(s, [(5.15, 5.05), (5.4, 5.05), (5.4, 4.72), (5.65, 4.72)], BLUE)
    path(s, [(5.15, 5.45), (5.4, 5.45), (5.4, 5.78), (5.65, 5.78)], ACCENT)
    # UNet
    box(s, 10.45, 4.35, 2.1, 1.8, "UNet", "predicts the noise", fill=INK, color=PAPER, size=20)
    path(s, [(7.4, 4.72), (10.45, 4.72)], BLUE)
    label(s, 7.55, 4.42, 2.8, "added to the step embedding", 11, BLUE)
    path(s, [(7.4, 5.78), (10.45, 5.78)], ACCENT)
    label(s, 7.55, 5.48, 2.8, "cross-attention", 11, ACCENT)
    path(s, [(11.95, 2.9), (11.95, 4.35)])
    label(s, 12.0, 3.45, 0.9, "z_t, t", 13, INK, PP_ALIGN.LEFT, True)
    # loss
    box(s, 8.0, 6.25, 2.2, 0.62, "Loss (error)", "guess vs. true noise", fill=LOCAL_FILL, line=ACCENT, size=15)
    path(s, [(11.5, 6.15), (11.5, 6.56), (10.2, 6.56)])
    label(s, 11.55, 6.3, 1.5, "UNet’s guess", 12, INK, PP_ALIGN.LEFT)
    box(s, 5.65, 6.28, 1.75, 0.56, "Same true noise ε", fill=PAPER, line=GREY, size=13)
    path(s, [(7.4, 6.56), (8.0, 6.56)], GREY)
    legend(s)


def generation(prs):
    s = new_slide(prs, "Generation: the only input is a caption (no image)", "3 · Our approach · generation",
                  "No photo goes in. We start from pure random noise. At each of 200 steps the UNet predicts the noise "
                  "twice, with and without the caption, and we push toward the caption version. A little noise is "
                  "removed and the loop repeats. The VAE decoder turns the final latent into the image. Model A uses only "
                  "the word tokens, B only the sentence vector, and C both. The bird shown is one selected output.")
    box(s, 0.75, 2.15, 2.0, 1.1, "Pure random noise", "z_T, 64×64×4")
    box(s, 3.85, 2.15, 2.1, 1.1, "UNet", "predicts the noise", fill=INK, color=PAPER, size=20)
    box(s, 6.65, 2.15, 2.4, 1.1, "Remove some noise", "guided by the caption (w = 4)")
    path(s, [(2.75, 2.7), (3.85, 2.7)])
    path(s, [(5.95, 2.7), (6.65, 2.7)])
    path(s, [(7.85, 2.15), (7.85, 1.75), (4.9, 1.75), (4.9, 2.15)], ACCENT, width=3)
    label(s, 5.0, 1.45, 2.8, "repeat 200 times", 14, ACCENT, bold=True)
    box(s, 10.0, 2.15, 2.55, 1.1, "VAE decoder", "after the last step", fill=INK, color=PAPER)
    path(s, [(9.05, 2.7), (10.0, 2.7)])
    label(s, 9.05, 2.35, 0.95, "z₀", 14, INK, bold=True)
    # text
    box(s, 0.75, 4.5, 2.0, 1.25, "Caption", "“bright blue bird, short pointed beak”")
    box(s, 3.35, 4.62, 2.0, 1.0, "CLIP text encoder", "reads the words", fill=FROZEN, line=GREY, dashed=True)
    box(s, 5.95, 4.2, 1.75, 0.75, "Sentence vector", "B, C", fill=GLOBAL_FILL, line=BLUE, size=14)
    box(s, 5.95, 5.3, 1.75, 0.75, "Word tokens", "A, C", fill=LOCAL_FILL, line=ACCENT, size=14)
    path(s, [(2.75, 5.12), (3.35, 5.12)])
    path(s, [(5.35, 4.92), (5.65, 4.92), (5.65, 4.57), (5.95, 4.57)], BLUE)
    path(s, [(5.35, 5.32), (5.65, 5.32), (5.65, 5.67), (5.95, 5.67)], ACCENT)
    path(s, [(7.7, 4.57), (8.05, 4.57), (8.05, 3.75), (5.35, 3.75), (5.35, 3.25)], BLUE)
    path(s, [(7.7, 5.67), (8.4, 5.67), (8.4, 3.95), (4.5, 3.95), (4.5, 3.25)], ACCENT)
    image = ROOT / "results/gallery/model_C/prompt03_seed0.png"
    if image.is_file():
        s.shapes.add_picture(str(image), Inches(10.15), Inches(4.0), Inches(2.25), Inches(2.25))
        path(s, [(11.27, 3.25), (11.27, 4.0)])
        label(s, 9.9, 6.35, 2.75, "New 256×256 image (model C)", 12)
    legend(s)


def sequence(prs):
    s = new_slide(prs, "Generating one image (UML sequence diagram)", "Alternative · UML",
                  "Read from top to bottom. The loop frame is the denoising process, repeated 200 times.")
    names = [("User", 1.3, CARD, INK, False), ("CLIP text encoder", 3.9, FROZEN, GREY, True),
             ("DDIM sampler", 6.7, CARD, INK, False), ("UNet", 9.6, INK, INK, False),
             ("VAE decoder", 11.9, INK, INK, False)]
    for name, x, fill, line, dashed in names:
        box(s, x - 0.9, 1.65, 1.8, 0.55, name, fill=fill, line=line,
            color=PAPER if fill == INK else INK, dashed=dashed, size=13)
        path(s, [(x, 2.2), (x, 7.15)], GREY, head=False, dashed=True, width=1)
    frame = rect(s, 5.5, 3.95, 5.1, 1.85, fill=PAPER, line=ACCENT, shape=MSO_SHAPE.RECTANGLE, width=1.5)
    frame.fill.background()
    label(s, 5.55, 3.98, 2.2, "loop  [200 steps]", 12, ACCENT, PP_ALIGN.LEFT, True)

    def msg(a, b, y, content, back=False, color=INK):
        path(s, [(a, y), (b, y)], color, dashed=back, width=1.5)
        label(s, min(a, b) + 0.05, y - 0.29, abs(b - a) - 0.1, content, 12, color)

    msg(1.3, 3.9, 2.65, "1. caption")
    msg(3.9, 6.7, 3.05, "2. sentence vector + word tokens", back=True)
    label(s, 6.8, 3.35, 3.0, "3. draw random noise z_T", 12, INK, PP_ALIGN.LEFT)
    msg(6.7, 9.6, 4.6, "4. z_t, step t, with and without text")
    msg(9.6, 6.7, 5.05, "5. two noise predictions", back=True)
    label(s, 6.8, 5.35, 3.8, "6. combine them: slightly cleaner latent", 12, INK, PP_ALIGN.LEFT)
    msg(6.7, 11.9, 6.25, "7. final latent z₀")
    msg(11.9, 1.3, 6.85, "8. 256×256 bird image", back=True)


def main() -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(int(W * 914400)), Emu(int(H * 914400))
    training(prs)
    generation(prs)
    sequence(prs)
    out = ROOT / "results/diagram_preview/diagram_preview.pptx"
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
