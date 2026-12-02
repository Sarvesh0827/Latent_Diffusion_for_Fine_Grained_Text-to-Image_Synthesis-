#!/usr/bin/env python3
"""Write the final report draft (two-column Word document) to report/Group 3.docx.

Numbers come from report_kit/tables/tables.json, figures from report_kit/figures/,
references from report_kit/references.bib (cited in the text as {key} or {key1,key2}).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_report_docs import FIG, TABLES, columns, format_reference, read_bib

OUT = ROOT / "report"
BIB = {e["key"]: e for e in read_bib()}
CITED: list[str] = []
BLACK = RGBColor(0, 0, 0)


FIGURE_ORDER = ["fig01_dataset_examples", "fig02_training_pipeline", "fig03_generation_pipeline",
                "fig04_models_ABC", "fig14_clip_swap_metric_example", "fig08_sampling_sweep", "fig15_vae_two_rows",
                "fig13_color_swap_selected", "fig09_separate_guidance", "fig10_pathway_removal",
                "fig11_qualitative_ABC"]
SUBSCRIPT = re.compile(r"_(\{[^}]*\}|[A-Za-z0-9θ∅]+)")


def add_runs(paragraph, text, size=None, bold=None, italic=None, font=None):
    """Add text to a paragraph, turning x_y into x with subscript y."""
    pieces = SUBSCRIPT.split(text)
    for i, piece in enumerate(pieces):
        if not piece:
            continue
        run = paragraph.add_run(piece.strip("{}") if i % 2 else piece)
        run.font.subscript = bool(i % 2) or None
        if size:
            run.font.size = Pt(size)
        if font:
            run.font.name = font
        run.bold, run.italic = bold, italic


def figrefs(text: str) -> str:
    return re.sub(r"<(fig\w+)>", lambda m: f"Fig. {FIGURE_ORDER.index(m.group(1)) + 1}", text)


def cite(text: str) -> str:
    text = figrefs(text)
    def replace(match):
        numbers = []
        for key in match.group(1).split(","):
            key = key.strip()
            if key not in BIB:
                raise SystemExit(f"unknown citation key: {key}")
            if key not in CITED:
                CITED.append(key)
            numbers.append(CITED.index(key) + 1)
        return "[" + ", ".join(str(n) for n in sorted(numbers)) + "]"

    return re.sub(r"\{([a-z]+\d{4}[a-z0-9]*(?:\s*,\s*[a-z]+\d{4}[a-z0-9]*)*)\}", replace, text)


class Paper:
    def __init__(self) -> None:
        self.doc = Document()
        self.figures = 0
        self.tables = 0
        normal = self.doc.styles["Normal"]
        normal.font.name, normal.font.size = "Times New Roman", Pt(10)
        pf = normal.paragraph_format
        pf.space_after, pf.space_before, pf.line_spacing = Pt(0), Pt(0), 1.0
        for level, size in ((1, 10), (2, 10)):
            style = self.doc.styles[f"Heading {level}"]
            style.font.name, style.font.size, style.font.color.rgb = "Times New Roman", Pt(size), BLACK
            style.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
            style.font.bold, style.font.italic = level == 1, level == 2
            style.paragraph_format.space_before = Pt(7 if level == 1 else 4)
            style.paragraph_format.space_after = Pt(3 if level == 1 else 1)
            style.paragraph_format.keep_with_next = True
        s = self.doc.sections[0]
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.left_margin = s.right_margin = Inches(0.68)
        s.top_margin, s.bottom_margin = Inches(0.72), Inches(0.8)

    def section(self, ncols: int) -> None:
        columns(self.doc.add_section(WD_SECTION.CONTINUOUS), ncols)

    def centered(self, text, size, bold=False, after=3):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(after)
        r = p.add_run(text)
        r.font.size, r.bold = Pt(size), bold

    def h1(self, text):
        h = self.doc.add_heading(text, 1)
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def h2(self, text):
        self.doc.add_heading(text, 2)

    def para(self, text, indent=True, lead=None):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if indent:
            p.paragraph_format.first_line_indent = Inches(0.15)
        if lead:
            p.add_run(lead + " ").italic = True
        add_runs(p, cite(text))
        return p

    def para_with_link(self, before, url, after):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.add_run(before)
        rel = p.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                               is_external=True)
        link = p._p.makeelement(qn("w:hyperlink"), {qn("r:id"): rel})
        run = p.add_run(url)
        run.font.color.rgb, run.font.underline, run.font.size = RGBColor(0x0B, 0x4F, 0x9C), True, Pt(8.5)
        link.append(run._r)
        p._p.append(link)
        p.add_run(after)

    def items(self, entries):
        for entry in entries:
            p = self.doc.add_paragraph(style="List Bullet")
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(p, cite(entry))

    def equation(self, text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(3)
        add_runs(p, text, size=9.5, italic=True, font="Cambria Math")

    def caption(self, text, before=1, after=5):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
        add_runs(p, cite(text), size=8.5)
        return p

    def figure(self, name, text, width=3.35, wide=False):
        self.figures += 1
        if FIGURE_ORDER[self.figures - 1] != name:
            raise SystemExit(f"figure order mismatch at {name}")
        if wide:
            self.section(1)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(4)
        p.add_run().add_picture(str(FIG / f"{name}.png"), width=Inches(width))
        self.caption(f"Fig. {self.figures}. {text}")
        if wide:
            self.section(2)

    def table(self, text, header, rows, widths, bold_row=None):
        self.tables += 1
        c = self.caption(f"TABLE {self.tables}. {text}", before=5, after=2)
        c.paragraph_format.keep_with_next = True
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, row in enumerate([header, *rows]):
            for j, value in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Inches(widths[j])
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = i < len(rows)
                add_runs(p, str(value), size=8,
                         bold=i == 0 or (bold_row is not None and i == bold_row + 1))
                edges = []
                if i == 0:
                    edges = [("top", 8), ("bottom", 4)]
                if i == len(rows):
                    edges.append(("bottom", 8))
                if edges:
                    borders = cell._tc.get_or_add_tcPr().makeelement(qn("w:tcBorders"), {})
                    for edge, size in edges:
                        e = borders.makeelement(qn(f"w:{edge}"), {qn("w:val"): "single", qn("w:sz"): str(size),
                                                                  qn("w:color"): "000000"})
                        borders.append(e)
                    cell._tc.get_or_add_tcPr().append(borders)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)


def rows_of(name):
    return TABLES[name][2]


def vae_crop() -> None:
    from PIL import Image

    grid = Image.open(FIG / "fig15_vae_reconstruction.png")
    grid.crop((0, 0, grid.width, grid.height // 2)).save(FIG / "fig15_vae_two_rows.png", dpi=(300, 300))


def build() -> None:
    vae_crop()
    main = {r[0].split()[0]: r for r in rows_of("table1_main_ablation")}  # keys A, B, C
    a, b, c = main["A"], main["B"], main["C"]
    p = Paper()

    p.centered("Dual-Conditioned Latent Diffusion for Fine-Grained Text-to-Image Synthesis on CUB-200", 17, True, 6)
    p.centered("Sarvesh Reshimwale, Naveen Aravapalli, Poushali Deb Purkayastha, Ishan Shah, Anushka Khadatkar", 11)
    p.centered("Group 3 · Department of Applied Data Intelligence, San José State University", 10, after=8)
    p.section(2)

    # ------------------------------------------------------------ abstract
    ab = p.doc.add_paragraph()
    ab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = ab.add_run("Abstract—")
    r.bold, r.italic = True, True
    r.font.size = Pt(9)
    body = ab.add_run(
        "Text-to-image models must place the colors named in a caption on the correct parts of an object, which is "
        "hard for fine-grained categories such as bird species. We build a latent diffusion model for 256×256 bird "
        "generation on CUB-200-2011, writing and training the autoencoder and denoising UNet in PyTorch and using a "
        "frozen pretrained CLIP text encoder. We ask whether the caption should reach the UNet as word tokens "
        "(model A, our baseline), as one sentence vector (model B), or both (model C), using identical parameter "
        f"counts and training. At equal training, C obtains the best Fréchet Inception Distance (FID {c[1]}, versus "
        f"{b[1]} for B and {a[1]} for A). Its caption-retrieval score is slightly above A and well above B, but all "
        "three models stay near chance on a color-swap test, so improved attribute binding is not shown. Separate "
        "guidance strengths for the two text pathways further improve model C from FID 20.52 to 19.71 and "
        "R-precision from 8.9% to 10.9% without retraining. Several published methods still achieve lower FID.")
    body.bold, body.font.size = True, Pt(9)

    # ------------------------------------------------------------ introduction
    p.h1("I. INTRODUCTION")
    p.para("Fine-grained text-to-image synthesis asks a model to draw an image that follows a detailed description. "
           "The CUB-200-2011 bird dataset {wah2011cub} is a demanding example: its 200 species look alike, and its "
           "captions {reed2016captions} name parts and colors, for instance a red crown or white wing bars. A model "
           "can produce a plausible bird while ignoring which part each color belongs to. This problem is usually "
           "called attribute binding.", indent=False)
    p.para("Diffusion models {ho2020ddpm} produce high-quality images and can be steered by text, but running them "
           "directly on pixels is expensive. Latent diffusion {rombach2022ldm} first compresses images with an "
           "autoencoder, which makes 256×256 training practical on a single 24 GB GPU, our setting.")
    p.para("Text can condition such a model in two ways. A sequence of word features can be attended to by the "
           "image features (a local pathway), or a single sentence vector can modulate every layer (a global "
           "pathway). Large systems combine both {saharia2022imagen}, but their contributions are difficult to "
           "separate there. Our question is whether the combination is better than either pathway alone on a "
           "fine-grained dataset. Our hypothesis was that the combined model beats both single-pathway models on "
           "text alignment (CLIP score and a color-swap test) without hurting FID.")
    p.para("Our contributions are: (1) a latent diffusion system with the VAE, UNet, forward and reverse processes, "
           "timestep conditioning and text guidance implemented in PyTorch; (2) a matched comparison of three "
           "text-conditioning designs; (3) an analysis of when each pathway matters during sampling; and (4) the "
           "use of separate guidance strengths for the two pathways. The hypothesis turns out to be only partly "
           "supported.")
    p.figure("fig01_dataset_examples", "CUB-200-2011 training images after preprocessing, each with one of its ten "
                                       "captions.")

    # ------------------------------------------------------------ related work
    p.h1("II. RELATED WORKS")
    p.h2("A. Text-to-Image GANs")
    p.para("Generative adversarial networks established the standard benchmarks on CUB. StackGAN "
           "{zhang2017stackgan} generates a coarse image and refines it to higher resolution. AttnGAN "
           "{xu2018attngan} adds word-level attention across several stages, and DM-GAN {zhu2019dmgan} refines "
           "images with a dynamic memory. DF-GAN {tao2022dfgan} replaces the stacked design with a single-stage "
           "network that fuses text into image features. These methods report strong FID on CUB, but adversarial "
           "training can be difficult to stabilize.")
    p.h2("B. Diffusion Models")
    p.para("Denoising diffusion probabilistic models {ho2020ddpm} learn to predict the noise added to an image. A "
           "cosine noise schedule {nichol2021improved} improves training, and DDIM {song2021ddim} samples with far "
           "fewer steps. Adaptive group normalization and an improved UNet {dhariwal2021beat}, building on the "
           "U-Net architecture {ronneberger2015unet}, are now common. Classifier-free guidance {ho2022cfg} trades "
           "diversity for agreement with the condition. GLIDE {nichol2022glide} applies guided diffusion to text in "
           "pixel space, VQ-Diffusion {gu2022vqdiffusion} runs diffusion over discrete image tokens, and latent "
           "diffusion {rombach2022ldm} operates in the space of an autoencoder {kingma2014vae} with cross-attention "
           "{vaswani2017attention} for conditioning.")
    p.h2("C. Text Conditioning and the Gap")
    p.para("CLIP {radford2021clip} provides text features that align with images. Imagen {saharia2022imagen} "
           "conditions on both a pooled text embedding and the full sequence from a large language model. Using "
           "more than one guidance strength has precedent for separate image and text conditions "
           "{brooks2023ip2p}. In the work we reviewed, we did not find a comparison of global, local and combined "
           "text conditioning on CUB with matched parameters and training. We target that gap. We do not claim a "
           "new model family.")

    # ------------------------------------------------------------ method
    p.h1("III. METHOD")
    p.h2("A. Overview")
    p.para("Training takes an image and its caption: the image is encoded into a latent, noise is added, and a "
           "UNet learns to predict the noise given the timestep and caption (<fig02_training_pipeline>). Generation "
           "needs no input image (<fig03_generation_pipeline>): it starts from random noise, removes noise step by "
           "step under guidance from the caption, and decodes the final latent. The VAE and UNet are "
           "trained by us. The CLIP ViT-B/32 text encoder is pretrained and frozen. A pretrained VGG network is "
           "used inside the VAE perceptual loss, and CLIP and Inception networks are used for evaluation.")
    p.figure("fig02_training_pipeline", "Training: the inputs are an image and its caption. Only the UNet is "
                                        "updated in this stage.", width=5.7, wide=True)
    p.figure("fig03_generation_pipeline", "Generation: the only user input is a caption. Denoising starts from "
                                          "random noise and no photo is used.", width=5.7, wide=True)
    p.h2("B. Autoencoder")
    p.para("A KL-regularized autoencoder with downsampling factor 4 maps a 256×256×3 image to a 64×64×4 latent "
           "(65.55M parameters; channels 128, 256, 512, 512; two residual blocks per stage). The loss is the L1 "
           "reconstruction error plus 0.1 times the LPIPS perceptual distance {zhang2018lpips} plus 10⁻⁶ times the "
           "KL term, without an adversarial loss. It was trained for 80,000 micro-batches of 8 images with gradient "
           "accumulation 4 and AdamW (2×10⁻⁴). Latents are encoder means divided by their training-set standard "
           "deviation σ = 2.443.")
    p.h2("C. Diffusion Process")
    p.para("The forward process has a closed form,", indent=False)
    p.equation("z_t = √ᾱ_t · z_0 + √(1 − ᾱ_t) · ε,   ε ~ N(0, I),")
    p.para("with a cosine schedule {nichol2021improved} of T = 1000 steps. The UNet ε_θ is trained with the "
           "mean squared error", indent=False)
    p.equation("L = E ‖ ε − ε_θ(z_t, t, c) ‖²,")
    p.para("where c is the text condition and t is uniform over all steps.", indent=False)
    p.h2("D. Denoising UNet and Conditioning")
    p.para("The UNet (81.13M parameters) uses resolutions 64, 32, 16 and 8 with 128, 256, 384 and 512 channels, two "
           "residual blocks per level and one skip connection per level. Self-attention is applied at 16 and 8, and "
           "cross-attention at 32, 16, 8 and the bottleneck, with 8 heads. The timestep is embedded sinusoidally, "
           "passed through a small network, and applied in every residual block by adaptive group normalization "
           "{dhariwal2021beat}:")
    p.equation("h ← GroupNorm(h) · (1 + s) + b,")
    p.para("where the scale s and shift b are linear functions of the embedding. The global pathway projects the "
           "CLIP end-of-text feature and adds it to this embedding. The local pathway supplies the 77 CLIP token "
           "features as cross-attention keys and values.", indent=False)
    p.h2("E. Three Conditioning Designs")
    p.para("<fig04_models_ABC> defines the models. A uses only the local pathway and serves as our baseline in the style of "
           "latent diffusion. B uses only the global pathway; its cross-attention receives a learned null token. C "
           "uses both. All modules exist in all models, so parameter counts are identical.")
    p.figure("fig04_models_ABC", "The three models differ only in which text pathway is active. FID values are at "
                                 "400k micro-batches.", width=5.9, wide=True)
    p.h2("F. Training")
    p.para("Each UNet is trained on cached latents of the 5,994 training images (one center crop per image, no "
           "augmentation), choosing one of the ten captions at random. We use AdamW with learning rate 10⁻⁴, "
           "micro-batches of 8 with accumulation 8, gradient clipping at 1, mixed precision, and an exponential "
           "moving average (0.9999) of the weights. The caption is dropped with probability 0.1 to enable guidance. "
           "The matched comparison uses 400k micro-batches, about 50,000 weight updates. B and C were also "
           "continued to 500k.")
    p.para("All code is written in PyTorch without a diffusion library, and all training and evaluation runs on one "
           "NVIDIA RTX 4090. Image latents and CLIP text features are computed once and cached, so neither the VAE "
           "encoder nor CLIP runs during UNet training. Checkpoints store the raw weights, their moving average, the "
           "optimizer state and the step count, and the averaged weights are used for all results.")
    p.h2("G. Guidance and Sampling")
    p.para("Classifier-free guidance {ho2022cfg} combines predictions without and with text, "
           "ε = ε_∅ + w (ε_c − ε_∅). Because model C has two pathways, we also split the guidance direction:")
    p.equation("ε = ε_∅ + w_g (ε_g − ε_∅) + w_l (ε_c − ε_g),")
    p.para("where ε_g sees only the sentence vector. With w_g = w_l this equals standard guidance (we verified this "
           "numerically); otherwise each step needs three network evaluations instead of two.", indent=False)
    p.para("Reported results use DDIM {song2021ddim} with 200 deterministic steps, starting at the last step with "
           "ᾱ ≥ 0.001. Clipping the predicted clean latent proved essential. Our first DDIM sampler, which started "
           "at the final step without clipping, produced color noise, and an unclipped DDPM sampler drifted to a "
           "latent standard deviation of 5.7 (data: 1.0) against 1.6 with clipping.")

    # ------------------------------------------------------------ results
    p.h1("IV. RESULTS")
    p.h2("A. Dataset, Metrics and Protocol")
    p.para("CUB-200-2011 {wah2011cub} contains 11,788 images with the official split of 5,994 training and 5,794 "
           "test images, each with ten captions {reed2016captions}. Images are cropped to the bounding box enlarged "
           "by 1.1, resized so the shorter side is 256, center-cropped and scaled to [−1, 1].")
    p.para("FID {heusel2017fid} compares Inception features of 10,000 images generated from test captions with those "
           "of all test images (lower is better). CLIP similarity {hessel2021clipscore} is the mean cosine "
           "similarity between an image and its caption. R-precision is the share of images whose own caption ranks "
           "first among 100 candidates (chance 1%). For the color-swap test, 20 prompt pairs that exchange two "
           "colors are sampled with 64 shared noise seeds, giving 2,560 images per model; an image counts as correct "
           "if it scores higher with its own prompt than with the swapped one (chance 50%). We score this with CLIP "
           "ViT-B/32 and with the larger ViT-L/14, which does not condition the generator. Intervals are 95% "
           "bootstrap intervals over prompt pairs. We also report the Inception score {salimans2016is}. "
           "<fig14_clip_swap_metric_example> illustrates the swap measure: the score with the requested caption "
           "(aligned) is compared with the score after exchanging the colors (swapped).")
    p.figure("fig14_clip_swap_metric_example", "Aligned and swapped CLIP scores for two images from model C "
             "(selected for a visible head). Correct means only that the scorer preferred the requested caption.",
             width=5.4, wide=True)
    p.para("Sampling settings were chosen on training captions with model C (2,048 images per setting). FID improved "
           "from 40.5 at guidance w = 1 to 32.0 at w = 4 and worsened beyond it (50 steps, clip ±5). At w = 4, 200 "
           "steps gave 29.9 and widening the clip range to ±8, the largest value tried, gave 24.7. We use w = 4, "
           "200 steps and clip ±8 for all models (<fig08_sampling_sweep>). Because the test captions are not used for "
           "this choice, the reported test scores are not tuned on the test set. Settings tuned on model C could "
           "still favor it slightly over A and B.")
    p.figure("fig08_sampling_sweep", "Sampling settings on training captions (model C, 2,048 images). Left: "
             "guidance strength. Right: steps, clip range and DDIM noise η at w = 4.", width=5.9, wide=True)
    p.h2("B. Autoencoder")
    v = rows_of("table6_vae")[0]
    p.para(f"On test images the autoencoder reaches PSNR {v[0]} dB, SSIM {v[1]} and LPIPS {v[2]}. The FID of its "
           f"reconstructions is {v[3]}, far below that of any generated set, so it is not the main limit on image "
           "quality (<fig15_vae_two_rows>).")
    p.figure("fig15_vae_two_rows", "Autoencoder examples: original (left) and reconstruction (right).", width=2.2)
    p.h2("C. Matched Comparison")
    p.table("Matched comparison at 400k (test captions; w = 4, 200 steps). Swap: 2,560 images, chance 50%.",
            ["Model", "FID ↓", "IS ↑", "CLIP ↑", "R-prec ↑", "Swap B/32", "Swap L/14"],
            [[n, r[1], r[2], r[3], r[4] + "%", r[5] + "%", r[6] + "%"]
             for n, r in (("A (words)", a), ("B (sentence)", b), ("C (both)", c))],
            [0.82, 0.42, 0.36, 0.47, 0.46, 0.42, 0.42], bold_row=2)
    p.para(f"Table 1 gives the main result. C has the best FID, {c[1]}, an improvement of 4.3 over B and 7.6 over "
           f"the baseline A. Its CLIP similarity and R-precision ({c[4]}%) are only slightly above A ({a[4]}%) and "
           f"clearly above B ({b[4]}%), which suggests that word tokens carry most of the caption information. "
           "Training losses over the last 25k micro-batches before 400k were nearly equal (0.127 to 0.129), so the "
           "differences are not visible in the loss. The Inception scores use an ImageNet network and are not "
           "comparable with published CUB values.")
    refs = {(r[0], r[1]): r for r in rows_of("table7_clip_reference_points")}
    real, none = refs[("vit_b32", "real photos")], refs[("vit_b32", "model C no text")]
    p.para(f"For scale, real test photos reach an R-precision of {real[3]}% and model C without any text {none[3]}%. "
           "Model C at 500k reaches 8.9%, so captions clearly influence the images.")
    p.h2("D. Attribute Binding")
    p.para("All models are at or near chance on the swap test (Table 1). With ViT-B/32, C exceeds A by 2.2 points "
           "(interval 0.0 to 4.5) and equals B; with ViT-L/14, C is nominally below both, and no difference is "
           "reliable. <fig13_color_swap_selected> shows selected partial successes: the head color sometimes follows the swap while the "
           "wing color does not. In the top-ranked examples we inspected, none placed both colors correctly in both "
           "prompts.")
    p.figure("fig13_color_swap_selected", "Color swap with shared noise within each pair. These are selected partial "
                                          "successes out of 240 attempts per model and are not typical. The table "
                                          "inside the figure reports the unselected test.", width=5.6, wide=True)
    p.h2("E. Comparison with Published Methods")
    published = rows_of("table2_published_baselines")
    p.table("FID on CUB. Published values {gu2022vqdiffusion} use 30,000 images and their own protocols.",
            ["Method", "FID ↓", "Images"],
            [[r[0].replace(" (extra pretraining data)", " (extra data)"), r[1], r[3]] for r in published],
            [1.95, 0.5, 0.65])
    big = published[-2][1]
    p.para(f"With 30,000 images model C reaches FID {big}, numerically better than StackGAN and AttnGAN, but worse "
           "than DM-GAN, DF-GAN {tao2022dfgan} and both VQ-Diffusion variants {gu2022vqdiffusion}. VQ-Diffusion-F "
           "was additionally pretrained on external data. The comparison is approximate because we did not rerun "
           "these methods and our preprocessing and FID implementation may differ.")
    p.h2("F. Separate Guidance")
    p.para("On training captions, FID over a grid of w_g and w_l (<fig09_separate_guidance>) was lowest at w_g = 4 and w_l = 6 (23.8, against "
           "26.5 for 4 and 4). Stronger sentence than word guidance was harmful (53.5 at w_g = 6, w_l = 2). Raising "
           "both to 6 gave a similar retrieval score but a worse FID (27.9). The best pair was then evaluated on "
           "test captions (Table 3).")
    guide = rows_of("table4_separate_guidance_test")
    p.table("Model C at 500k on test captions.",
            ["Sampling", "Images", "FID ↓", "CLIP ↑", "R-prec ↑"],
            [[n, r[1], r[2], r[3], r[4] + "%"] for n, r in zip(
                ("w = 3, 50 steps, ±5", "w = 4, tuned", "w = 4, tuned", "w_g = 4, w_l = 6"), guide)],
            [1.15, 0.55, 0.45, 0.5, 0.52], bold_row=3)
    p.para("Separate guidance lowers FID from 20.52 to 19.71 and raises R-precision from 8.9% to 10.9% with no "
           "retraining, at the cost of one more network evaluation per step. The gain is modest and was measured "
           "with one random seed. Table 3 also shows that tuned sampling alone lowers FID from 28.11 to 20.52 for "
           "the same weights.")
    p.figure("fig09_separate_guidance", "FID for separate guidance strengths on training captions (2,048 images, 50 "
                                        "steps).", width=2.35)
    p.h2("G. When Does Each Pathway Matter?")
    p.para("We removed one pathway of model C during part of sampling, calling steps with t ≥ 500 early and the rest "
           "late (<fig10_pathway_removal>). Removing word tokens early raises FID from 26.5 to 53.5 and drops R-precision to 1.5%. "
           "Removing the sentence vector early raises FID only to 30.5, and removing it late costs nothing (25.9). "
           "Thus word tokens dominate, and both pathways act mainly while the global image layout forms. Because the "
           "model was not trained with exactly one pathway removed, this is a probe rather than a retrained "
           "ablation.")
    p.figure("fig10_pathway_removal", "Effect of removing one text pathway during sampling (training captions).",
             width=5.8, wide=True)
    p.h2("H. Qualitative Results and Longer Training")
    p.para("<fig11_qualitative_ABC> compares the three models on identical prompts and noise. All follow dominant colors such as red "
           "or blue and produce convincing feather texture. Common failures are distorted heads and bodies, missing "
           "details, and colors on the wrong part; no model is best on every prompt. Longer training did not help "
           "uniformly: from 400k to 500k, B worsened from FID 24.99 to 26.98, while C changed little, from 20.68 to "
           "20.52.")
    p.figure("fig11_qualitative_ABC", "Same prompts and starting noise for A, B and C at 400k (first seed, not "
                                      "selected).", width=6.3, wide=True)

    # ------------------------------------------------------------ conclusion
    p.h1("V. CONCLUSIONS")
    p.para("We built a latent diffusion model for 256×256 bird generation and compared three ways of conditioning it "
           "on text with matched parameters and training. Combining the global and local pathways gave clearly the "
           "best FID and matched captions at least as well as the word-token baseline. The hypothesis is only partly "
           "supported: on the color-swap test the combined model was not clearly better, and no model reliably bound "
           "colors to body parts. Separate guidance strengths gave a further modest gain, and the analysis shows that "
           "word tokens matter most, particularly in early sampling steps.", indent=False)
    p.para("The study has several limitations: one training run per model, about 50,000 weight updates on 5,994 "
           "images without augmentation, 10,000 generated images for the main comparison, sampling settings tuned on "
           "model C, and text metrics based on CLIP, the same family that conditions the model and an imperfect judge "
           "of color placement. Future work should train longer with augmentation, add a skip connection per block and "
           "feed-forward layers after attention, supervise attention with the CUB part annotations, and repeat "
           "training with several seeds.")

    p.h1("CODE AVAILABILITY")
    p.para_with_link("Source code, configurations, result files and this report are available at ",
                     "https://github.com/Sarvesh0827/Latent_Diffusion_for_Fine_Grained_Text-to-Image_Synthesis-",
                     " (private repository; access on request).")

    p.h1("ACKNOWLEDGMENT")
    p.para("We would like to express our sincere gratitude to Professor Taehee Jeong for giving us the opportunity to work on this project and for the guidance throughout the course. The feedback on our progress presentation, which asked us to explain the three model designs, the evaluation metrics, the baseline and the model inputs more clearly, helped us improve this work.", indent=False)

    p.h1("REFERENCES")
    for i, key in enumerate(list(CITED), 1):
        q = p.doc.add_paragraph()
        q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        q.paragraph_format.left_indent, q.paragraph_format.first_line_indent = Inches(0.24), Inches(-0.24)
        q.add_run(f"[{i}] {format_reference(BIB[key])}").font.size = Pt(8)

    OUT.mkdir(exist_ok=True)
    p.doc.save(OUT / "Group 3.docx")
    words = sum(len(q.text.split()) for q in p.doc.paragraphs)
    print(f"written: figures {p.figures}, tables {p.tables}, references {len(CITED)}, words about {words}")


if __name__ == "__main__":
    build()
