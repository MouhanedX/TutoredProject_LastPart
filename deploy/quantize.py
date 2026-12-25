"""Vitis AI 2.5 container step: float weights -> INT8 xmodel.
    python quantize.py {detector|classifier} {calib|export}   (FINETUNE=1: AdaQuant fast finetuning of the INT8 weights)"""
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = ["/ws/deploy", "/ws/training/classifier"]
from pytorch_nndct.apis import torch_quantizer  # noqa: E402

kind, mode = sys.argv[1:3]
calib = np.load("/ws/work/calib.npz")
out = "/ws/work/quant_" + kind


def weights(path):
    return {k: torch.from_numpy(v) for k, v in np.load(path).items()}


def nchw(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).float()


if kind == "detector":
    from detector_net import RawDetector
    net = RawDetector(json.load(open("/ws/models/detector/detector_cfg.json")))
    net.load_state_dict(weights("/ws/models/detector/detector.npz"))
    data, prep, bs, shape = calib["det"], lambda x: nchw(x) / 255.0, 4, (1, 3, 384, 640)
else:
    from model import SignNet
    net = SignNet()
    net.load_state_dict(weights("/ws/models/classifier/classifier.npz"))
    data, prep, bs, shape = calib["cls"], lambda x: (nchw(x) - 128) / 128, 100, (1, 3, 48, 48)

net.eval()
os.makedirs(out, exist_ok=True)
example = prep(data[:1])
q = torch_quantizer("calib" if mode == "calib" else "test", net, (example,), output_dir=out, device=torch.device("cpu"))
FT = os.environ.get("FINETUNE") == "1"


def loss(model, n):  # distance between INT8 and float outputs on calibration images
    with torch.no_grad():
        return sum(float((a - b).abs().mean()) for x, y in zip(data[:n], REF) for a, b in zip(tup(model(prep(x[None]))), y)) / n


def tup(o):
    return o if isinstance(o, (tuple, list)) else (o,)


if FT:
    with torch.no_grad():
        REF = [tup(net(prep(x[None]))) for x in data[:48]]
    if mode == "calib":
        q.fast_finetune(loss, (q.quant_model, 48))
    else:
        q.load_ft_param()

with torch.no_grad():
    if mode == "calib":
        for i in range(0, len(data), bs):
            q.quant_model(prep(data[i:i + bs]))
            print(kind, "calibrated", min(i + bs, len(data)), flush=True)
        q.export_quant_config()
    else:
        q.quant_model(example)
        q.export_xmodel(output_dir=out, deploy_check=False)
