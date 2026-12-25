"""Defects of a sign seen by a live camera: tilt, perspective, burnt-out light, colour cast, fine stripes (moire), glare,
blur. Used to train (train.py --robust) and to test (robust_test.py)."""
import math

import torch
import torch.nn.functional as F


def warp(x, tilt, persp, zoom=(.8, 1.2), shift=.1, size=48, move=0.):
    """72x72 context crop -> size x size view, tilted by up to `tilt` degrees with perspective; move: motion blur."""
    n, d = len(x), x.device
    u = lambda a, b: torch.rand(n, device=d) * (b - a) + a  # noqa: E731
    t, s, asp = u(-tilt, tilt) * math.pi / 180, u(*zoom) / 1.5, u(.9, 1.1)
    # a tilted sign has a larger upright box: zoom out so that its corners stay in view, as the detector's box does
    s = s * (1 + .35 * t.abs().sin())
    c, si = t.cos(), t.sin()
    H = torch.stack([c * s * asp, -si * s, u(-shift, shift), si * s, c * s / asp, u(-shift, shift),
                     u(-persp, persp), u(-persp, persp), torch.ones(n, device=d)], 1).view(n, 3, 3)
    g = (torch.arange(size, device=d) + .5) * 2 / size - 1
    P = torch.stack([g.repeat(size), g.repeat_interleave(size), torch.ones(size * size, device=d)])
    q = H @ P
    grid = (q[:, :2] / q[:, 2:]).transpose(1, 2).view(n, size, size, 2)
    if not move:
        return F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    a, m = u(0, math.pi), u(0, move)
    v = torch.stack([a.cos() * m, a.sin() * m], 1)[:, None, None]
    return sum(F.grid_sample(x, grid + k * v, padding_mode="border", align_corners=False) for k in (-1, -.5, 0, .5, 1)) / 5


def light(v, over=(1., 2.4), cast=.2, gamma=(.7, 1.3)):
    """v in [0,1]: exposure (clipped to white), colour cast, contrast curve."""
    n, d = len(v), v.device
    u = lambda a, b, k=1: (torch.rand(n, k, device=d) * (b - a) + a)[:, :, None, None]  # noqa: E731
    return (v.clamp(1e-4, 1) ** u(*gamma) * u(*over) * u(1 - cast, 1 + cast, 3)).clamp(0, 1)


def stripes(v, moire=.12, glare=.6):
    """Fine stripes (moire) and a soft reflection."""
    n, _, h, w = v.shape
    d = v.device
    u = lambda a, b, k=1: (torch.rand(n, k, device=d) * (b - a) + a)[:, :, None, None]  # noqa: E731
    y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=d), torch.linspace(-1, 1, w, device=d), indexing="ij")
    a = u(0, math.pi)
    v = v * (1 + u(0, moire) * torch.sin((a.cos() * x + a.sin() * y) * u(12, 70) + u(0, 6.3, 3)))
    r = ((x - u(-1, 1)) ** 2 + (y - u(-1, 1)) ** 2) / u(.1, .6) ** 2
    return (v + u(0, glare) * torch.exp(-r) * (torch.rand(n, 1, 1, 1, device=d) < .4)).clamp(0, 1)


def small_sign(x, size=48):
    """A box much larger than its sign: a small sign on a plain, tilted, coloured rectangle. No class."""
    n, d = len(x), x.device
    small = F.interpolate(x, 24, mode="area")
    k = torch.randint(12, 24, (1,)).item()
    small = F.interpolate(small, k, mode="bilinear")
    page = torch.rand(n, 3, 1, 1, device=d) * 1.2 - .2
    warm = torch.rand(n, device=d) < .5     # half of them yellow / orange / white, like many signs
    page[warm] = torch.stack([torch.ones(n, device=d), torch.rand(n, device=d) * 1.1 - .1, torch.rand(n, device=d) * 1.8 - .8], 1)[warm][:, :, None, None]
    c = (page.expand(n, 3, 72, 72)).clone()
    bg = torch.rand(n, 3, 1, 1, device=d) - .9
    b = int(torch.randint(8, 16, (1,)))
    c[:, :, :, :b] = bg
    c[:, :, :, -b:] = bg
    o, p = int(torch.randint(b, 72 - k - b + 1, (1,))) if 72 - k - 2 * b >= 0 else (72 - k) // 2, int(torch.randint(12, 60 - k, (1,)))
    c[:, :, p:p + k, o:o + k] = small
    return warp(c, 45, .15, zoom=(1.2, 1.5), size=size)


def defects(x):
    """Random mix for training: x in [-1,1], 72x72 -> [-1,1], 48x48."""
    n, d = len(x), x.device
    v = (warp(x, 35, .15, move=.06 if torch.rand(1) < .5 else 0.) + 1) / 2
    m = torch.rand(n, device=d) < .6
    v[m] = light(v[m])
    m = torch.rand(n, device=d) < .5
    v[m] = stripes(v[m])
    if torch.rand(1) < .4:
        k = int(torch.randint(14, 40, (1,)))
        v = F.interpolate(F.interpolate(v, k, mode="area"), 48, mode="bilinear")
    v = v + torch.randn_like(v) * torch.rand(n, 1, 1, 1, device=d) * .05
    return v.clamp(0, 1) * 2 - 1
