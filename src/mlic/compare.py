"""Draw the README's comparisons with other models.

python -m mlic.compare
"""

from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES = Path("docs/figures")
OURS, GREY, INK, SOFT_INK = "#257de0", "#c2c2c2", "#191919", "#666666"
FONTS = ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
ENCODERS = {
    "clip-b32_linear_bce_image": "CLIP ViT-B/32",
    "dinov3-b16_linear_bce_image": "DINOv3 ViT-B/16",
    "siglip2-b16_linear_bce_image": "SigLIP2 ViT-B/16",
    "siglip2-so400m_linear_bce_both": "SigLIP2 SO400M",
    "siglip2-so400m_finetune_both_b4_randomq": "Ours",
}


def encoder_rows() -> list[tuple[str, float]]:
    scores = pd.read_csv("results/test.csv", index_col="run").mAP
    return [(label, 100 * scores[run]) for run, label in ENCODERS.items()]


def coco_rows() -> list[tuple[str, float]]:
    table = pd.read_csv("results/coco80.csv")
    return list(zip(table.model, table.mAP, strict=True))


CHARTS = {  # file name -> (title, rows)
    "encoders_18_class": ("mAP (%) on the 18-class test split", encoder_rows),
    "coco80": ("mAP (%) on COCO-80 (val2014)", coco_rows),
}


def bar(ax, y: float, value: float, colour: str) -> None:
    """A bar from zero with its far corners rounded by 8 image pixels."""
    corner = ax.transData.inverted().transform([(0, 0), (8, 8)])
    rx, ry = abs(corner[1] - corner[0])
    low, high = y - 0.26, y + 0.26
    points = [(0, low), (value - rx, low), (value, low), (value, low + ry)]
    points += [(value, high - ry), (value, high), (value - rx, high), (0, high), (0, low)]
    line, curve = Outline.LINETO, Outline.CURVE3
    codes = [Outline.MOVETO, line, curve, curve, line, curve, curve, line, Outline.CLOSEPOLY]
    ax.add_patch(PathPatch(Outline(points, codes), facecolor=colour, linewidth=0))


def chart(rows: list[tuple[str, float]], title: str, path: Path) -> plt.Figure:
    """Ranked bars: our model in colour, the others in grey, each with its value."""
    rows = sorted(rows, key=lambda row: row[1])
    labels, values = zip(*rows, strict=True)
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": FONTS}):
        fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 0.55), dpi=200)
        ax.set(xlim=(0, 104), ylim=(-0.5, len(rows) - 0.5), xticks=[])
        ax.set_yticks(range(len(rows)), labels, fontsize=11)
        ax.set_title(title, loc="left", fontsize=11, color=SOFT_INK, pad=8)
        ax.tick_params(length=0, pad=8)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color(GREY)
        fig.tight_layout()
        for y, (tick, value) in enumerate(zip(ax.get_yticklabels(), values, strict=True)):
            ours = labels[y].startswith("Ours")
            weight = "bold" if ours else "normal"
            bar(ax, y, value, OURS if ours else GREY)
            tick.set(color=INK, fontweight=weight)
            ax.text(
                value + 1,
                y,
                f"{value:.1f}",
                va="center_baseline",
                fontsize=11,
                color=INK,
                fontweight=weight,
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    return fig


def main() -> None:
    for name, (title, rows) in CHARTS.items():
        chart(rows(), title, FIGURES / f"{name}.png")
        print(f"wrote {FIGURES / name}.png")


if __name__ == "__main__":
    main()
