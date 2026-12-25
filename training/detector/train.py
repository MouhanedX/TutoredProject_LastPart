"""Train a DPU-friendly (C3 + ReLU) one-class sign detector on GTSDB.

    python training/detector/train.py --arch c3relu_a --pretrained yolov5nu.pt
    python training/detector/train.py --arch c3relu_b  --pretrained yolov8n.pt
"""
import argparse
import json
import os
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import intersect_dicts

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("TSR_DATA", ROOT))  # folder holding DataSets/ and work/ (dataset, COCO weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="c3relu_a")
    ap.add_argument("--pretrained", default="yolov5nu.pt", help="COCO checkpoint to transfer")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    model = YOLO(str(Path(__file__).parent / f"{a.arch}.yaml"), task="detect")
    src = YOLO(str(DATA / "work" / a.pretrained)).model.float().state_dict()
    keep = intersect_dicts(src, model.model.state_dict())
    print(f"transferred {len(keep)}/{len(model.model.state_dict())} tensors from {a.pretrained}")
    init = ROOT / "work" / f"{a.arch}_init.pt"
    init.parent.mkdir(exist_ok=True)
    model.model.load_state_dict(keep, strict=False)
    torch.save({"model": model.model, "train_args": {}}, init)

    # load the transferred weights as the checkpoint to fine-tune
    model = YOLO(str(init), task="detect")
    model.train(
        data=str(DATA / "work" / "gtsdb_sign" / "data.yaml"), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch,
        project=str(ROOT / "work" / "detect"), name=a.arch, exist_ok=True, device=0, workers=3, cache="disk",
        optimizer="AdamW", lr0=1e-3, lrf=0.01, cos_lr=True, warmup_epochs=3, patience=0, close_mosaic=20,
        degrees=3, scale=0.6, translate=0.1, hsv_v=0.5, hsv_s=0.6, fliplr=0.5, mixup=0.05, seed=0,
    )
    best = YOLO(str(ROOT / "work" / "detect" / a.arch / "weights" / "best.pt"))
    r = best.val(data=str(DATA / "work" / "gtsdb_sign" / "data.yaml"), imgsz=a.imgsz, split="val", batch=8,
                 project=str(ROOT / "work" / "detect"), name=f"{a.arch}_val", exist_ok=True)
    out = ROOT / "results" / "training" / f"detector_train_{a.arch}.json"
    out.write_text(json.dumps({"arch": a.arch, "epochs": a.epochs, "imgsz": a.imgsz, "transferred": len(keep),
                               "val": {k: float(v) for k, v in r.results_dict.items()}}, indent=1))


if __name__ == "__main__":
    main()
