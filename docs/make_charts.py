"""Draws the charts of the README from the measured files in results/. Writes docs/figures/*.png.
    python docs/make_charts.py"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "docs" / "figures"
BLUE, GREY, ORANGE, INK, SOFT, GRID = "#257de0", "#a9b1bb", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.labelcolor": SOFT, "axes.edgecolor": GRID})


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def clean(ax, title, grid="x"):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis=grid, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white", dpi=160)
    plt.close(fig)
    print("written", name)


def dumbbell(ax, rows, low, high, digits=1):
    """rows: [(name, first, final)] in %, one line per test."""
    for i, (_, a, b) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([a, b], [y, y], color=GRID, lw=5, solid_capstyle="round", zorder=1)
        ax.scatter([a], [y], s=85, color=GREY, edgecolor="white", lw=1.5, zorder=3)
        ax.scatter([b], [y], s=85, color=BLUE, edgecolor="white", lw=1.5, zorder=4)
        gap = (high - low) * .018
        for v, final in ((a, False), (b, True)):  # the final value in bold, the first one in grey
            left = v < (a if final else b)
            ax.text(v + (-gap if left else gap), y, f"{v:.{digits}f}", ha="right" if left else "left", va="center", fontsize=9.5,
                    color=INK if final else SOFT, fontweight="bold" if final else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(low, high)
    ax.set_ylim(-.6, len(rows) - .4)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g} %" if x <= 100 else "")


def legend(fig, items, y=.985):
    h = [plt.Line2D([], [], marker="o", ls="", ms=8, color=c, label=n) for n, c in items]
    fig.legend(handles=h, loc="upper right", ncols=len(h), frameon=False, fontsize=10, bbox_to_anchor=(.99, y))


def accuracy():
    hard, new = load("accuracy/first_models_board_int8_hard_signs.json"), load("accuracy/final_models_board_int8.json")
    p = lambda d, *k: 100 * (d[k[0]] if len(k) == 1 else d[k[0]][k[1]] if len(k) == 2 else d[k[0]][k[1]][k[2]])  # noqa: E731
    tests = [("Signs found on road photos", ("gtsdb", "recall")), ("Detector mAP50 on road photos", ("gtsdb", "map50")),
             ("Full system F1 (right box and right name)", ("system", "known_only", "f1")), ("Close-up signs found", ("closeups", "recall")),
             ("Classifier, GTSRB test set", ("cls",)), ("Signs tilted up to 35°, right name", ("tilt35", "right")),
             ("Tilt, light and glare defects, right name", ("all", "right"))]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    dumbbell(ax, [(n, p(hard, *k), p(new, *k)) for n, k in tests], 55, 104, 2)
    clean(ax, "Accuracy on the board (INT8): first models and final models")
    legend(fig, [("first models", GREY), ("final models", BLUE)])
    fig.tight_layout()
    save(fig, "accuracy_progress.png")


def defects():
    text = (RES / "accuracy" / "classifier_defects_pc.txt").read_text(encoding="utf-8")
    first, final = ({m[0].strip(): float(m[1]) for m in re.findall(r"^  (.{24}) right name +([\d.]+) %", part, re.M)}
                    for part in text.split("Final classifier"))
    names = {"clean": "no defect", "tilt up to 20": "tilt up to 20°", "tilt up to 35": "tilt up to 35°", "motion blur": "motion blur",
             "burnt-out light": "burnt-out light", "stripes + glare": "stripes and glare", "all together": "all together"}
    fig, ax = plt.subplots(figsize=(10, 3.7))
    dumbbell(ax, [(n, first[k], final[k]) for k, n in names.items()], 74, 101)
    clean(ax, "Classifier: signs given the right name, by defect added to the test signs")
    legend(fig, [("trained without defects", GREY), ("trained with defects", BLUE)], .93)
    ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=11, fontweight="bold", pad=26)
    fig.tight_layout()
    save(fig, "classifier_defects.png")


def bars(ax, rows, title, unit="", right=1.2, fmt="{:g}"):
    """rows: [(name, value, highlighted)]"""
    v = [r[1] for r in rows]
    y = range(len(rows) - 1, -1, -1)
    ax.barh(list(y), v, height=.52, color=[BLUE if r[2] else GREY for r in rows])
    for i, r in zip(y, rows):
        ax.text(r[1] + max(v) * .015, i, fmt.format(r[1]) + unit, va="center", fontsize=10, color=INK, fontweight="bold" if r[2] else "normal")
    ax.set_yticks(list(y), [r[0] for r in rows])
    ax.set_xlim(0, max(v) * right)
    ax.set_ylim(-.6, len(rows) - .4)
    clean(ax, title)
    ax.grid(False)
    ax.set_xticks([])


def speed():
    base = load("accuracy/previous_system_board.json")
    link = load("speed/usb_link.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 3.3))
    bars(a, [("Python, 640×640 input", round(base["fps_without_decode"], 1), 0), ("C++ and new networks, the PC decodes", round(link["raw_4"]["fps"], 1), 0),
             ("Everything on the board, 720p video", 35, 0), ("The same video, memory corrected", 41.3, 1)], "Recorded pictures analysed per second")
    a.texts[2].set_text("34 to 36")
    bars(b, [("Through a Python relay", 18.5, 0), ("Straight to the C++ engine", 31.4, 0), ("Final detector, memory corrected", 37, 1)],
         "1080p pictures sent by the PC, per second")
    b.texts[0].set_text("18 to 19")
    fig.tight_layout(w_pad=3)
    save(fig, "speed_progress.png")


def stops():
    names = ["Power-on settings", "DPU port HP0 lowered alone", "Throttling removed", "Final settings, with the camera at 30 FPS"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3), gridspec_kw=dict(width_ratios=(1, 1, 1)))
    for ax, t, v, u in ((a, "Pictures per second", (38.2, 4.7, 41.3, 41.0), ""), (b, "Board stops over 20 ms", (12, 124, 0, 0), ""),
                        (c, "Longest stop", (213, 767, 2, 9), " ms")):
        bars(ax, [(n, x, i == 3) for i, (n, x) in enumerate(zip(names, v))], t, u, 1.3)
        if ax is not a:
            ax.set_yticks([])
    fig.tight_layout(w_pad=2)
    save(fig, "board_stops.png")


def smoothing():
    s = load("accuracy/smoothing.json")["test"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 2.6))
    names = [("No smoothing", "raw"), ("Past pictures only", "causal"), ("Past and future pictures", "lookahead")]
    for ax, key, t, k in ((a, "flicker", "Changes of name or box (flicker)", 1), (b, "false_any", "False boxes drawn", 1),
                          (c, "F1", "F1, right box and right name", 100)):
        bars(ax, [(n, round(s[m][key] * k, 2), m == "lookahead") for n, m in names], t, " %" if k == 100 else "", 1.3)
        if ax is not a:
            ax.set_yticks([])
    fig.tight_layout(w_pad=2)
    save(fig, "smoothing.png")


def timeline():
    """One 720p picture, from the camera to the result (means of results/speed/live_camera.md; the fifth step is the rest of the total)."""
    steps = [("Camera to board (USB)", 25, "camera"), ("JPEG decoding", 21, "cpu"), ("Preparation 640×384", 4, "cpu"), ("Detector", 22, "dpu"),
             ("Boxes, crops, classifier, waits", 18, "cpu"), ("Smoothing: waits for the next pictures", 150, "wait")]
    colour = dict(camera="#00b894", cpu=BLUE, dpu=ORANGE, wait="#cfd5dc")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    t = 0
    for i, (n, d, k) in enumerate(steps):
        y = len(steps) - 1 - i
        ax.barh(y, d, left=t, height=.55, color=colour[k])
        ax.text(t + d + 3, y, f"{d} ms", va="center", fontsize=10)
        t += d
    ax.axvline(t, color=SOFT, lw=1.5, ls=(0, (6, 4)))
    ax.text(t + 3, len(steps) - 1, f"result sent: about {t} ms", va="center", fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(steps))[::-1], [s[0] for s in steps])
    ax.set_xlim(0, 310)
    clean(ax, "One 720p picture on the board, from capture to result")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g} ms")
    h = [plt.Rectangle((0, 0), 1, 1, color=colour[k], label=n) for k, n in (("camera", "camera and USB"), ("cpu", "CPU"), ("dpu", "DPU"), ("wait", "deliberate wait"))]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(.4, -.12), ncols=4, frameon=False, fontsize=10)
    fig.tight_layout()
    save(fig, "picture_timeline.png")


if __name__ == "__main__":
    for f in (accuracy, defects, speed, stops, smoothing, timeline):
        f()
