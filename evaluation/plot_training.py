"""Draws results/training/training_curves.png from the training records in results/training/ (validation data only).
    python evaluation/plot_training.py"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

T = Path(__file__).resolve().parents[1] / "results" / "training"
BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 9, "text.color": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.labelcolor": SOFT, "axes.edgecolor": GRID})


def curve(name, column):
    return [100 * float(r[column]) for r in csv.DictReader(open(T / name))]


def accuracy(name):
    return [100 * h["val_acc"] for h in json.load(open(T / name))["history"]]


def panel(ax, title, lines, low):
    """lines: [(name, colour, values in %)]; low: bottom of the axis, the first epochs under it are not drawn."""
    for name, colour, v in lines:
        ax.plot(range(1, len(v) + 1), v, color=colour, lw=2, solid_capstyle="round", solid_joinstyle="round",
                label=f"{name} (best {max(v):.1f} %)" if max(v) < 99 else f"{name} (best {max(v):.2f} %)")
    ax.set_ylim(low, 100)
    ax.set_xlim(1, len(lines[0][2]))
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=10)
    ax.set_xlabel("epoch")
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:g} %")
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK)


fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), dpi=150)
panel(a, "Detector, second training (close-ups): 210 pictures", [
    ("mAP50", BLUE, curve("detector_closeups_curve.csv", "val/mAP50")),
    ("mAP50-95", ORANGE, curve("detector_closeups_curve.csv", "val/mAP50-95"))], 40)
panel(b, "Classifier: validation accuracy, 5,850 signs", [
    ("first training", BLUE, accuracy("classifier_train_final.json")),
    ("final training, with defects", ORANGE, accuracy("classifier_train_robust.json"))], 90)
fig.tight_layout(w_pad=3)
fig.savefig(T / "training_curves.png", facecolor="white")
print("written", T / "training_curves.png")
