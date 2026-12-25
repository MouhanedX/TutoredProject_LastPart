"""Build the one-class ("sign") YOLO dataset from GTSDB.

train/val are split from GTSDB/Train only; GTSDB/Test is never used for training,
model selection, calibration or threshold choice.

DataSets/GTSDB/Train/labels keeps only the last box of every image (506 of 852 signs), so the training boxes
come from the official annotation file gtsdb_train_gt.txt. The Test labels are complete (361 signs).
"""
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("TSR_DATA", ROOT))  # folder holding DataSets/ and work/
SRC = DATA / "DataSets" / "GTSDB"
OUT = DATA / "work" / "gtsdb_sign"
VAL_FRACTION, SEED = 0.15, 42


def official_boxes():
    """frame -> YOLO lines of the official GTSDB training annotations (1360x800 images)."""
    out = defaultdict(list)
    for line in (Path(__file__).parent / "gtsdb_train_gt.txt").read_text().splitlines():
        name, *v = line.split(";")
        x1, y1, x2, y2, _ = map(int, v)
        out[Path(name).stem].append(f"0 {(x1 + x2) / 2720:.6f} {(y1 + y2) / 1600:.6f} {(x2 - x1) / 1360:.6f} {(y2 - y1) / 800:.6f}")
    return out


def lines_of(split, stem, official):
    if split == "Train":
        return official.get(stem, [])
    f = SRC / split / "labels" / f"{stem}.txt"
    return ["0 " + " ".join(l.split()[1:]) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def write(split: str, part: str, names, official):
    for kind in ("images", "labels"):
        (OUT / part / kind).mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copy2(SRC / split / "images" / n, OUT / part / "images" / n)
        # no sign -> empty label file (background example)
        with open(OUT / part / "labels" / f"{Path(n).stem}.txt", "w") as f:
            for line in lines_of(split, Path(n).stem, official):
                print(line, file=f)

def main():
    shutil.rmtree(OUT, ignore_errors=True)
    names = sorted(p.name for p in (SRC / "Train" / "images").iterdir())
    random.Random(SEED).shuffle(names)
    k = round(len(names) * VAL_FRACTION)
    test = sorted(p.name for p in (SRC / "Test" / "images").iterdir())
    for split, part, n in (("Train", "val", names[:k]), ("Train", "train", names[k:]), ("Test", "test", test)):
        write(split, part, sorted(n), official_boxes())
        print(part, len(n))
    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: sign\n")


if __name__ == "__main__":
    main()
