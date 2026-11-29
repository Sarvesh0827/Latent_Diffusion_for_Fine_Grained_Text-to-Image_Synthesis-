#!/usr/bin/env python3
"""Report-ready figures and tables, generated from the saved results into report_kit/.

Charts are sized for a two-column paper (3.4 in = one column, 7.0 in = full width) at 300 dpi.
Diagram figures are cut from slide renders given with --slides (folder with s1.png ... s21.png).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KIT = ROOT / "report_kit"
FIG = KIT / "figures"
TAB = KIT / "tables"
# First three slots of a colour-blind-safe categorical palette; grey marks published work.
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
MODEL_COLOR = {"A": BLUE, "B": AQUA, "C": ORANGE}
INK, MUTED = "#191919", "#666666"
PUBLISHED = {"AttnGAN": (23.98, 4.36), "DM-GAN": (16.09, None), "DF-GAN": (14.81, 5.10)}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42,
})


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def final(name: str) -> dict:
    return load(f"runs/final/{name}/metrics.json")


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("figure", name)


def font(size: int, bold: bool = False):
    return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)


# ---------------------------------------------------------------- charts
def chart_baselines() -> None:
    rows = [("VQ-Diffusion-F (publ.)*", 10.32, GREY),
            ("VQ-Diffusion-B (publ.)", 11.94, GREY),
            ("AttnGAN (published)", PUBLISHED["AttnGAN"][0], GREY),
            ("DM-GAN (published)", PUBLISHED["DM-GAN"][0], GREY),
            ("DF-GAN (published)", PUBLISHED["DF-GAN"][0], GREY),
            ("A, baseline (400k)", final("A_400k")["fid"], BLUE),
            ("B, global only (400k)", final("B_400k")["fid"], AQUA),
            ("C, global+local (400k)", final("C_400k")["fid"], ORANGE),
            ("C (500k), 30k images", final("C_500k_30k")["fid"], ORANGE),
            ("C (500k), separate guid.", final("C_500k_dual")["fid"], ORANGE)]
    rows.sort(key=lambda r: r[1], reverse=True)
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.68)
    ax.set_yticks(y, [r[0] for r in rows])
    for i, r in enumerate(rows):
        ax.text(r[1] + 0.4, i, f"{r[1]:.2f}", va="center", fontsize=7)
    ax.set_xlim(0, 33)
    ax.set_xlabel("FID on CUB (lower is better)\n* pretrained on extra data")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    save(fig, "fig06_fid_vs_published")


def chart_ablation() -> None:
    runs = {k: final(f"{k}_400k") for k in "ABC"}
    swap = load("results/extra/swap_summary.json")["scorers"]["vit_b32"]
    panels = [
        ("FID (lower is better)", [runs[k]["fid"] for k in "ABC"], "{:.2f}", None),
        ("CLIP similarity (higher)", [runs[k]["clip_similarity"] for k in "ABC"], "{:.4f}", None),
        ("R-precision, % (chance 1)", [100 * runs[k]["clip_r_precision"] for k in "ABC"], "{:.1f}", 1),
        ("Swap accuracy, % (chance 50)", [100 * swap[f"{k}_400k"]["accuracy"] for k in "ABC"], "{:.1f}", 50),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9))
    for ax, (title, values, fmt, chance) in zip(axes, panels):
        ax.bar(range(3), values, color=[MODEL_COLOR[k] for k in "ABC"], width=0.65)
        for i, (key, v) in enumerate(zip("ABC", values)):
            top = 100 * swap[f"{key}_400k"]["ci95"][1] if "Swap" in title else v  # keep labels above error bars
            ax.text(i, top + max(values) * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=7)
        if "Swap" in title:
            errors = np.array([[v - 100 * swap[f"{k}_400k"]["ci95"][0], 100 * swap[f"{k}_400k"]["ci95"][1] - v]
                               for k, v in zip("ABC", values)]).T
            ax.errorbar(range(3), values, yerr=errors, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        if chance is not None:
            ax.axhline(chance, color=MUTED, linewidth=0.8, linestyle="--")
        ax.set_xticks(range(3), list("ABC"))
        ax.set_ylim(0, max(values) * 1.22)  # bars start at zero
        ax.set_title(title)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig07_ablation_metrics")


def sweep_runs() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "runs/sweep").glob("*/metrics.json")]


def chart_sweep() -> None:
    runs = sweep_runs()
    base = sorted((r for r in runs if r["ddim_steps"] == 50 and r.get("x0_clip", 5) == 5 and r.get("ddim_eta", 0) == 0),
                  key=lambda r: r["guidance_w"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.1), gridspec_kw={"width_ratios": [1.2, 1]})
    w = [r["guidance_w"] for r in base]
    a.plot(w, [r["fid"] for r in base], "o-", color=ORANGE, linewidth=2, markersize=4)
    for r in base:
        a.annotate(f"{r['fid']:.1f}", (r["guidance_w"], r["fid"]), textcoords="offset points", xytext=(0, 5),
                   ha="center", fontsize=6.5)
    a.set_xlabel("guidance strength w (50 steps, clip 5)")
    a.set_ylabel("FID (lower is better)")
    a.set_ylim(28, 44)
    a.grid(alpha=0.2)

    def pick(steps, clip, eta=0.0):
        return next(r["fid"] for r in runs if r["guidance_w"] == 4 and r["ddim_steps"] == steps
                    and r.get("x0_clip", 5) == clip and r.get("ddim_eta", 0) == eta)

    rows = [("50 steps, clip 5", pick(50, 5)), ("100 steps, clip 5", pick(100, 5)), ("200 steps, clip 5", pick(200, 5)),
            ("200, clip 5, eta 0.5", pick(200, 5, 0.5)), ("200, clip 5, eta 1", pick(200, 5, 1.0)),
            ("200 steps, clip 3", pick(200, 3)), ("200 steps, clip 8", pick(200, 8))]
    y = np.arange(len(rows))[::-1]
    best = min(v for _, v in rows)
    b.barh(y, [v for _, v in rows], color=[ORANGE if v == best else GREY for _, v in rows], height=0.65)
    b.set_yticks(y, [n for n, _ in rows])
    for yy, (_, v) in zip(y, rows):
        b.text(v + 0.5, yy, f"{v:.1f}", va="center", fontsize=6.5)
    b.set_xlim(0, 52)
    b.set_xlabel("FID at w = 4")
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0, labelcolor=INK)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig08_sampling_sweep")


def chart_dual() -> None:
    values = np.array([[load(f"runs/dual_sweep/wg{g}.0_wl{l}.0/metrics.json")["fid"] for l in (2, 4, 6)]
                       for g in (2, 4, 6)])
    cmap = LinearSegmentedColormap.from_list("blue", ["#0d366b", "#257de0", "#dcebfb"])  # darker = better FID
    fig, ax = plt.subplots(figsize=(3.0, 2.4))
    ax.imshow(values, cmap=cmap, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if values[i, j] < 34 else INK, fontweight="bold" if values[i, j] == values.min() else None)
    ax.set_xticks(range(3), ["2", "4", "6"])
    ax.set_yticks(range(3), ["2", "4", "6"])
    ax.set_xlabel("word-token strength $w_l$")
    ax.set_ylabel("sentence strength $w_g$")
    ax.set_title("FID, training captions (darker is better)")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "fig09_separate_guidance")


def chart_pathway() -> None:
    base = load("runs/dual_sweep/wg4.0_wl4.0/metrics.json")
    rows = [("nothing removed", base, GREY)]
    for path, label, color in (("global", "sentence", AQUA), ("local", "words", BLUE)):
        for stage in ("late", "early", "all"):
            rows.append((f"{label}: {stage} steps", load(f"runs/pathway/drop_{path}_{stage}/metrics.json"), color))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, key, title, scale, top in ((a, "fid", "FID (lower is better)", 1, 68),
                                       (b, "clip_r_precision", "R-precision, % (higher is better)", 100, 10)):
        ax.barh(y, [scale * r[1][key] for r in rows], color=[r[2] for r in rows], height=0.65)
        for yy, r in zip(y, rows):
            ax.text(scale * r[1][key] + top * 0.01, yy, f"{scale * r[1][key]:.1f}", va="center", fontsize=6.5)
        ax.set_xlim(0, top)
        ax.set_title(title)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
    a.set_yticks(y, [r[0] for r in rows])
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig10_pathway_removal")


# ---------------------------------------------------------------- image figures
def dataset_examples() -> None:
    from src.data.cub import CubDataset
    from src.data.transforms import minus1_1_to_pil

    ds = CubDataset(ROOT / "data/cub/CUB_200_2011", split="train", require_captions=True)
    picks = [i * (len(ds) // 4) + 17 for i in range(4)]
    canvas = Image.new("RGB", (4 * 256 + 3 * 12, 256 + 150), "white")
    draw = ImageDraw.Draw(canvas)
    for col, i in enumerate(picks):
        x = col * 268
        canvas.paste(minus1_1_to_pil(ds[i]["image"]), (x, 0))
        draw.multiline_text((x + 2, 262), "\n".join(textwrap.wrap(ds.samples[i]["captions"][0], 31)[:6]),
                            fill="black", font=font(17))
    canvas.save(FIG / "fig01_dataset_examples.png", dpi=(300, 300))
    print("figure fig01_dataset_examples")


def qualitative() -> None:
    prompts = (ROOT / "results/gallery/prompts.txt").read_text(encoding="utf-8").splitlines()
    prompts = [p.split(". ", 1)[1] for p in prompts if p[:1].isdigit()]
    for name, picks in (("fig11_qualitative_ABC", range(6)), ("fig11b_qualitative_ABC_all12", range(12))):
        left, top, cell, gap = 190, 96, 256, 6
        picks = list(picks)
        chunks = [picks[i : i + 6] for i in range(0, len(picks), 6)]
        block = top + 3 * (cell + gap)
        canvas = Image.new("RGB", (left + 6 * (cell + gap), block * len(chunks)), "white")
        draw = ImageDraw.Draw(canvas)
        for c, chunk in enumerate(chunks):
            for col, p in enumerate(chunk):
                x = left + col * (cell + gap)
                draw.multiline_text((x + 2, c * block + 6), "\n".join(textwrap.wrap(prompts[p], 23)[:4]),
                                    fill="black", font=font(21))
            for row, (key, label) in enumerate((("A", "A (baseline)\nwords"), ("B", "B\nsentence"), ("C", "C\nboth"))):
                y = c * block + top + row * (cell + gap)
                draw.multiline_text((8, y + 100), label, fill="black", font=font(24, True))
                for col, p in enumerate(chunk):
                    im = Image.open(ROOT / f"results/gallery/model_{key}/prompt{p + 1:02d}_seed0.png")
                    canvas.paste(im, (left + col * (cell + gap), y))
        canvas.save(FIG / f"{name}.png", dpi=(300, 300))
        print("figure", name)


def from_slides(folder: Path) -> None:
    # (output name, slide number, top, bottom) with positions in inches on the 13.333 x 7.5 slide
    crops = [("fig02_training_pipeline", 8, 1.70, 7.32), ("fig03_generation_pipeline", 9, 1.42, 7.32),
             ("fig04_models_ABC", 7, 1.58, 6.38), ("fig13_color_swap_selected", 13, 1.45, 7.38),
             ("fig14_clip_swap_metric_example", 6, 1.58, 5.38)]
    for name, number, top, bottom in crops:
        image = Image.open(folder / f"s{number}.png").convert("RGB")
        sx, sy = image.width / 13.333, image.height / 7.5
        image.crop((int(0.6 * sx), int(top * sy), int(12.75 * sx), int(bottom * sy))).save(
            FIG / f"{name}.png", dpi=(300, 300))
        print("figure", name)


def copies() -> None:
    for src, dst in (("results/figures/training_loss.png", "fig05_training_loss.png"),
                     ("results/figures/C_500k_samples.png", "fig12_real_vs_generated_unselected.png"),
                     ("runs/vae/vae_recon_grid.png", "fig15_vae_reconstruction.png"),
                     ("results/sampler_compare.png", "fig16_ddpm_fix_comparison.png"),
                     ("samples/demo_C.png", "fig17_ddim_failure_before_fix.png")):
        shutil.copyfile(ROOT / src, FIG / dst)
        print("figure", dst)


# ---------------------------------------------------------------- tables
def tables() -> dict:
    a, b, c = final("A_400k"), final("B_400k"), final("C_400k")
    swap = load("results/extra/swap_summary.json")["scorers"]
    refs = load("results/extra/references.json")
    pct = lambda v: f"{100 * v:.1f}"
    out: dict[str, tuple[str, list[str], list[list[str]]]] = {}
    out["table1_main_ablation"] = (
        "Matched comparison at 400k micro-steps on test captions (10,000 images per model; w=4, DDIM 200, clip 8). "
        "Swap accuracy uses 2,560 images per model; chance is 50%.",
        ["Model", "FID", "IS (ImageNet)", "CLIP sim", "R-prec (%)", "Swap B/32 (%)", "Swap L/14 (%)"],
        [[name, f"{m['fid']:.2f}", f"{m['inception_score_imagenet']:.2f}", f"{m['clip_similarity']:.4f}",
          pct(m["clip_r_precision"]), pct(swap["vit_b32"][k]["accuracy"]), pct(swap["vit_l14"][k]["accuracy"])]
         for name, k, m in (("A (baseline, words)", "A_400k", a), ("B (sentence)", "B_400k", b),
                            ("C (both)", "C_400k", c))])
    out["table2_published_baselines"] = (
        "Comparison with published CUB results. Published FID values as listed in Table 1 of the VQ-Diffusion paper "
        "(30,000 images), IS from the DF-GAN paper; ours use our preprocessing and FID code, so the comparison is "
        "approximate. IS is omitted for our models because it uses a different network.",
        ["Method", "FID", "IS", "Images for FID"],
        [["StackGAN", "51.89", "-", "30,000"], ["AttnGAN", "23.98", "4.36", "30,000"],
         ["DM-GAN", "16.09", "-", "30,000"], ["DF-GAN", "14.81", "5.10", "30,000"],
         ["VQ-Diffusion-B", "11.94", "-", "30,000"], ["VQ-Diffusion-F (extra pretraining data)", "10.32", "-", "30,000"],
         ["Ours C, 400k", f"{c['fid']:.2f}", "-", "10,000"],
         ["Ours C, 500k", f"{final('C_500k_30k')['fid']:.2f}", "-", "30,000"],
         ["Ours C, 500k, separate guidance", f"{final('C_500k_dual')['fid']:.2f}", "-", "10,000"]])
    rows = []
    for label, name, folder in (("Progress check: 200k, sampler producing noise, 1,000 images", "eval", "runs/unet_C"),
                                ("500k, DDIM fixed, 1,000 images", "eval_500k", "runs/unet_C"),
                                ("Same settings, 10,000 images, all species", "C_500k_default", "runs/final"),
                                ("Tuned: w 3->4, steps 50->200, clip 5->8", "C_500k", "runs/final"),
                                ("Separate guidance (4, 6)", "C_500k_dual", "runs/final")):
        m = load(f"{folder}/{name}/metrics.json")
        rows.append([label, f"{m['fid']:.2f}"])
    out["table3_fid_progression_modelC"] = (
        "How model C's FID changed. Rows differ in more than training, so do not attribute the whole drop to training.",
        ["Stage (model C)", "FID"], rows)
    std, dual, big = final("C_500k"), final("C_500k_dual"), final("C_500k_30k")
    out["table4_separate_guidance_test"] = (
        "Model C at 500k on test captions. Strengths for separate guidance were chosen on training captions.",
        ["Sampling", "Images", "FID", "CLIP sim", "R-prec (%)"],
        [[n, f"{m['n_generated']:,}", f"{m['fid']:.2f}", f"{m['clip_similarity']:.4f}", pct(m["clip_r_precision"])]
         for n, m in (("Old settings (w=3, 50 steps, clip 5)", final("C_500k_default")), ("Standard guidance w=4", std),
                      ("Standard guidance w=4", big), ("Separate w_g=4, w_l=6", dual))])
    out["table5_longer_training"] = (
        "Longer training (not part of the matched comparison).", ["Model", "FID", "CLIP sim", "R-prec (%)"],
        [[n, f"{m['fid']:.2f}", f"{m['clip_similarity']:.4f}", pct(m["clip_r_precision"])]
         for n, m in (("B, 500k", final("B_500k")), ("C, 500k", std))])
    v = load("runs/vae/latent_scale.json")
    vf = load("results/vae_fid.json")
    out["table6_vae"] = (
        "VAE reconstruction quality on the test split.", ["PSNR (dB)", "SSIM", "LPIPS", "Reconstruction FID"],
        [[f"{v['psnr']:.2f}", f"{v['ssim']:.3f}", f"{v['lpips']:.3f}", f"{vf['vae_reconstruction_fid_full_test']:.2f}"]])
    out["table7_clip_reference_points"] = (
        "Reference points for the CLIP metrics on test captions.", ["Scorer", "Images", "CLIP sim", "R-prec (%)"],
        [[s, n.replace("_", " "), f"{m['clip_similarity']:.4f}", pct(m["clip_r_precision"])]
         for s, e in refs.items() for n, m in e.items()]
        + [["vit_b32", "model C 500k (10,000)", f"{std['clip_similarity']:.4f}", pct(std["clip_r_precision"])]])
    rows = []
    for s in ("vit_b32", "vit_l14"):
        for key in ("A_400k", "B_400k", "C_400k", "C_minus_A_400k", "C_minus_B_400k"):
            e = swap[s][key]
            value = e.get("accuracy", e.get("difference"))
            rows.append([s, key.replace("_400k", "").replace("_minus_", " - "), pct(value),
                         f"{pct(e['ci95'][0])} to {pct(e['ci95'][1])}"])
    out["table8_swap_intervals"] = (
        "Swap test: 20 prompt pairs, 64 noise seeds. 95% intervals resample whole prompt pairs.",
        ["Scorer", "Quantity", "Value (%)", "95% interval (%)"], rows)

    def esc(t: str) -> str:
        return t.replace("\\", "").replace("%", "\\%").replace("_", "\\_").replace("->", "$\\rightarrow$")

    tex, md = [], []
    for name, (caption, header, body) in out.items():
        tex += [f"% {name}", "\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{esc(caption)}}}",
                f"\\label{{tab:{name}}}", "\\resizebox{\\columnwidth}{!}{%",
                "\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\hline",
                " & ".join(esc(h) for h in header) + " \\\\", "\\hline",
                *[" & ".join(esc(x) for x in r) + " \\\\" for r in body], "\\hline", "\\end{tabular}}",
                "\\end{table}", ""]
        md += [f"## {name}", "", caption, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header),
               *["| " + " | ".join(r) + " |" for r in body], ""]
        csv = [",".join(f'"{x}"' for x in row) for row in [header, *body]]
        (TAB / f"{name}.csv").write_text("\n".join(csv), encoding="utf-8")
    (TAB / "tables.tex").write_text("\n".join(tex), encoding="utf-8")
    (TAB / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (TAB / "tables.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("tables", len(out))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--slides", required=True, help="Folder with slide renders s1.png ... (3200 px wide).")
    args = p.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    chart_baselines()
    chart_ablation()
    chart_sweep()
    chart_dual()
    chart_pathway()
    dataset_examples()
    qualitative()
    from_slides(Path(args.slides))
    copies()
    tables()


if __name__ == "__main__":
    main()
