"""PC step: trained Ultralytics checkpoint -> detector.npz + detector_cfg.json, and check that the plain-PyTorch
copy gives the same outputs.     python deploy/export_detector.py c3relu_a"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from detector_net import RawDetector

ROOT = Path(__file__).resolve().parents[1]


def main(arch):
    net = YOLO(str(ROOT / "work" / "detect" / arch / "weights" / "best.pt")).model.float().eval()
    keys = ("depth_multiple", "width_multiple", "backbone", "head")
    cfg = {k: net.yaml[k] for k in keys}
    raw = RawDetector(cfg).eval()
    sd = {k: v for k, v in net.state_dict().items() if ".dfl." not in k}
    raw.load_state_dict(sd, strict=True)

    x = torch.rand(1, 3, 384, 640)
    with torch.no_grad():
        ours, feats = raw(x), net(x)[1]
    for i in range(3):
        err = float((torch.cat(ours[2 * i:2 * i + 2], 1) - feats[i]).abs().max())
        assert err < 1e-3, f"stride {8 << i}: outputs differ by {err}"
    out = ROOT / "models" / "detector"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "detector.npz", **{k: v.numpy() for k, v in sd.items()})
    (out / "detector_cfg.json").write_text(json.dumps(cfg))
    print("exported", arch, "- outputs identical")


if __name__ == "__main__":
    main(sys.argv[1])
