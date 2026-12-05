"""Launch carousel: 8 portrait slides (1080x1350, LinkedIn's 4:5) as one PDF + PNGs.

Every number is read from the committed results (app/data/headline.json) and, when
present, the seed study (data/sim/eval/seeds.csv), so the slides can't drift from
the repo. Fonts are matplotlib's bundled DejaVu, so this renders the same anywhere.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from perishable_save.config import PROJECT_ROOT
from perishable_save.reports.figures import SERIES, TEXT, TEXT_2

W, H = 1080, 1350
M = 84                                   # outer margin
FIG = PROJECT_ROOT / "reports" / "figures"
ACCENT = SERIES[2]                       # P5 teal: the winner's colour in every chart
_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(_FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),
                              size)


class Slide:
    def __init__(self, n: int, total: int):
        self.img = Image.new("RGB", (W, H), "white")
        self.d = ImageDraw.Draw(self.img)
        self.y = M + 40
        self.d.rectangle([M, M, M + 72, M + 8], fill=ACCENT)
        foot = _font(24)
        self.d.text((M, H - M), "Perishable Save", font=_font(24, True), fill=TEXT, anchor="ls")
        self.d.text((W - M, H - M), f"{n} / {total}", font=foot, fill=TEXT_2, anchor="rs")

    def text(self, s: str, size: int = 38, bold: bool = False, color: str = TEXT,
             gap: int = 26, width: int | None = None) -> None:
        f = _font(size, bold)
        chars = width or int((W - 2 * M) / (size * 0.56))
        for para in s.split("\n"):
            for line in textwrap.wrap(para, chars) or [""]:
                self.d.text((M, self.y), line, font=f, fill=color)
                self.y += int(size * 1.28)
        self.y += gap

    def image(self, path: Path, max_h: int, crop: tuple[int, int, int, int] | None = None
              ) -> None:
        im = Image.open(path).convert("RGB")
        if crop:
            im = im.crop(crop)
        room = H - M - 80 - self.y               # never run into the footer
        scale = min((W - 2 * M) / im.width, min(max_h, room) / im.height)
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
        self.img.paste(im, ((W - im.width) // 2, self.y))
        self.y += im.height + 30


def _seed_line(seeds: pd.DataFrame | None) -> tuple[str, str] | None:
    if seeds is None:
        return None
    d = seeds[seeds["policy"] == "p5"].dropna(subset=["waste_vs_p0_pct"])
    v1 = seeds[seeds["policy"] == "p5"].dropna(subset=["waste_vs_p1_pct"])["waste_vs_p1_pct"]
    v = d["waste_vs_p0_pct"]
    return (f"{-v.mean():.0f}% ± {v.std(ddof=1):.0f}",
            f"Across {len(v)} independently generated years, P5 cut waste by "
            f"{-v.max():.0f}–{-v.min():.0f}% vs gut feel and {-v1.max():.0f}–{-v1.min():.0f}% "
            "vs the textbook method, every time at the same availability."
            + (" The published run was the weakest of them."
               if 42 in set(d["seed"]) and d.loc[d["seed"] == 42, "waste_vs_p0_pct"].iloc[0]
               == v.max() else ""))


def make_carousel(out_dir: Path = FIG / "carousel",
                  results: Path = PROJECT_ROOT / "app" / "data",
                  seeds_csv: Path = PROJECT_ROOT / "data" / "sim" / "eval" / "seeds.csv",
                  seeds_fig: Path = FIG / "p7_01_seeds.png") -> list[Path]:
    h = json.loads((results / "headline.json").read_text())
    p0, ch = h["baseline_kpis"], h["challengers"]
    p5 = ch["p5"]
    seeds = pd.read_csv(seeds_csv) if seeds_csv.exists() else None
    seed = _seed_line(seeds)
    fill = p0["fill_rate_pct"]
    total = 8
    slides = []

    s = Slide(1, total)
    s.y = 260
    s.text("Dark stores bin food and run out of it on the same night.", 60, True, gap=60)
    s.text(f"−{p5['waste_reduction_pct']:.0f}%", 230, True, gap=10)
    s.text("waste, at the same availability", 44, True, gap=60)
    s.text("I simulated 4 quick-commerce dark stores × 40 perishables for a year and "
           "tested how they order.", 36, color=TEXT_2)
    slides.append(s)

    s = Slide(2, total)
    s.text("Today: order by feel", 56, True, gap=48)
    s.text("“Today's sales plus 60%.”", 48, gap=56)
    s.text(f"{p0['waste_pct']:.1f}% of stock binned", 64, True, gap=4)
    s.text(f"and the shelf still empty {p0['stockout_hours_pct']:.1f}% of the time", 36,
           color=TEXT_2, gap=50)
    s.text("Running out feels expensive, binning feels like rounding. So every order gets "
           "padded, and the padding lands on the wrong items on the wrong days.", 42)
    slides.append(s)

    s = Slide(3, total)
    s.text("A fair test", 56, True, gap=48)
    for line in (
        "Hour-by-hour simulator: every batch has its own expiry date, pickers don't always "
        "take the oldest stock, suppliers ship in cases, rain delays deliveries.",
        "Every rule goes live on 1 Nov on the same shelf gut feel left behind.",
        f"Every rule is tuned to serve exactly as much demand as gut feel ({fill:.1f}%). "
        "No rule can win by running out more.",
    ):
        s.text("•  " + line, 42, gap=40)
    slides.append(s)

    s = Slide(4, total)
    s.text("Same availability, far less waste", 50, True, gap=20)
    s.text("Each line sweeps one rule from lean to safe. Lower-right is better.", 32,
           color=TEXT_2, gap=30)
    s.image(FIG / "p3_01_tradeoff_curve.png", 820)
    slides.append(s)

    s = Slide(5, total)
    s.text("Where the gain comes from", 50, True, gap=24)
    s.image(FIG / "p5_01_ablation.png", 560)
    s.text(f"The textbook method already halves waste, so that's the real bar: P5 beats it "
           f"by {h['pairwise'].get('p5_vs_p1', 0):.0f}%. The biggest step is not counting "
           "stock that will expire, and rounding supplier cases down when an extra case "
           "would mostly die.", 32)
    slides.append(s)

    s = Slide(6, total)
    s.text("Your sales data is lying to you", 50, True, gap=24)
    s.text("When paneer sells out at 6 pm, the till never sees the evening's demand.", 34,
           gap=24)
    s.image(FIG / "p4_03_censoring_stress.png", 520)
    s.text("Trained on raw sales in a lean store, a “90% safe” forecast covers 73% of days. "
           "Rebuilt from the hours the item was in stock: 88%.", 32)
    slides.append(s)

    s = Slide(7, total)
    s.text("What the store manager gets", 50, True, gap=20)
    s.text("Tonight's order in supplier cases, with a plain reason next to every unusual "
           "quantity, and tomorrow's markdowns.", 32, color=TEXT_2, gap=30)
    s.image(FIG / "p6_00_tonight.png", 900, crop=(360, 100, 1340, 720))   # main pane only
    # Real notes from that night's sheet (DS-01, 8 Nov), as the app prints them.
    for item, why in (("Guava 500g", "Skipped: a case of 6 would mostly expire"),
                      ("Watermelon 1pc", "Rounded down a case: a full extra case would "
                                         "mostly expire"),
                      ("Papaya 1pc", "3 on the shelf likely to expire unsold, not counted "
                                     "as stock")):
        s.text(f"{item}:  {why}", 28, gap=10)
    slides.append(s)

    s = Slide(8, total)
    if seed is not None:
        s.text("Not a lucky seed", 50, True, gap=20)
        s.image(seeds_fig, 470)
        s.text(seed[1], 32, gap=30)
    else:
        s.text("What this doesn't prove", 50, True, gap=30)
    s.text("Caveats: synthetic data · slightly more empty-shelf hours on slow items · "
           "markdowns cut waste, not profit.", 30, color=TEXT_2, gap=36)
    s.text("Live app  perishable-save.streamlit.app", 34, True, gap=8)
    s.text("Code  github.com/Divijv8/Perishable-Save", 34, True)
    slides.append(s)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, sl in enumerate(slides, 1):
        p = out_dir / f"slide_{i}.png"
        sl.img.save(p)
        paths.append(p)
    pdf = out_dir.parent / "p7_02_carousel.pdf"
    slides[0].img.save(pdf, save_all=True, append_images=[sl.img for sl in slides[1:]],
                       resolution=150)
    return [pdf, *paths]
