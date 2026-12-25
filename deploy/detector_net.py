"""Plain-PyTorch copy of the trained detector, without box decoding.

The Vitis AI 2.5 container (Python 3.7) has no Ultralytics 8.3, so the network is rebuilt here from the YAML
structure stored with the weights. Parameter names equal the Ultralytics ones ("model.N..."), so the weights
load with strict=True. Output: 6 maps (box, score) for strides 8, 16, 32.
"""
import torch
from torch import nn


class Conv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None):
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2 if p is None else p, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c, shortcut):
        super(Bottleneck, self).__init__()
        self.cv1 = Conv(c, c, 1)
        self.cv2 = Conv(c, c, 3)
        self.add = shortcut

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C3(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=True):
        super(C3, self).__init__()
        c = c2 // 2
        self.cv1 = Conv(c1, c)
        self.cv2 = Conv(c1, c)
        self.cv3 = Conv(2 * c, c2)
        self.m = nn.Sequential(*[Bottleneck(c, shortcut) for _ in range(n)])

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super(SPPF, self).__init__()
        self.cv1 = Conv(c1, c1 // 2)
        self.cv2 = Conv(c1 // 2 * 4, c2)
        self.m = nn.MaxPool2d(k, 1, k // 2)

    def forward(self, x):
        x = self.cv1(x)
        a = self.m(x)
        b = self.m(a)
        return self.cv2(torch.cat((x, a, b, self.m(b)), 1))


class Detect(nn.Module):
    """Box branch (4x16 DFL bins) and score branch (1 class) for every stride."""

    def __init__(self, ch, nc=1, reg=16):
        super(Detect, self).__init__()
        c2, c3 = max(16, ch[0] // 4, reg * 4), max(ch[0], min(nc, 100))
        self.cv2 = nn.ModuleList([nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * reg, 1)) for x in ch])
        self.cv3 = nn.ModuleList([nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, nc, 1)) for x in ch])

    def forward(self, xs):
        out = []
        for i in range(3):
            out += [self.cv2[i](xs[i]), self.cv3[i](xs[i])]
        return tuple(out)


class RawDetector(nn.Module):
    def __init__(self, cfg):
        super(RawDetector, self).__init__()
        depth, width = cfg["depth_multiple"], cfg["width_multiple"]
        mult = lambda c: int((c * width + 7) // 8 * 8)  # noqa: E731
        ch, layers, self.src = [], [], []
        for f, n, kind, args in cfg["backbone"] + cfg["head"]:
            n = max(round(n * depth), 1) if n > 1 else n
            kind = kind.split(".")[-1]
            src = f if isinstance(f, list) else [f]
            c1 = [ch[j] if ch else 3 for j in src]
            if kind == "Conv":
                c2 = mult(args[0])
                m = Conv(c1[0], c2, *args[1:])
            elif kind == "C3":
                c2 = mult(args[0])
                m = C3(c1[0], c2, n, args[1] if len(args) > 1 else True)
            elif kind == "SPPF":
                c2 = mult(args[0])
                m = SPPF(c1[0], c2, args[1])
            elif kind == "Upsample":
                c2, m = c1[0], nn.Upsample(scale_factor=2, mode="nearest")
            elif kind == "Concat":
                c2, m = sum(c1), nn.Identity()
            elif kind == "Detect":
                c2, m = 0, Detect(c1)
            else:
                raise ValueError(kind)
            m.concat = kind == "Concat"
            layers.append(m)
            ch.append(c2)
            self.src.append(src)
        self.model = nn.ModuleList(layers)

    def forward(self, x):
        y = []
        for i, m in enumerate(self.model):
            inp = [x if j == -1 else y[j] for j in self.src[i]]
            if m.concat:
                x = torch.cat(inp, 1)
            else:
                x = m(inp if len(inp) > 1 else inp[0])
            y.append(x)
        return x
