"""Fine-tune the final detector with the close-ups of make_closeups.py (large, tilted signs).
    python training/detector/finetune_closeups.py weights.pt closeups/data.yaml out_folder [epochs]"""
import sys

from ultralytics import YOLO

if __name__ == "__main__":
    w, data, out = sys.argv[1:4]
    YOLO(w, task="detect").train(
        data=data, imgsz=640, epochs=int(sys.argv[4]) if len(sys.argv) > 4 else 45, batch=16, project=out, name="closeups",
        exist_ok=True, device=0, workers=3, cache=False, optimizer="AdamW", lr0=6e-4, lrf=0.01, cos_lr=True, warmup_epochs=2,
        patience=0, close_mosaic=12, degrees=8, scale=0.6, translate=0.1, hsv_v=0.5, hsv_s=0.6, fliplr=0.5, seed=0, plots=False)
