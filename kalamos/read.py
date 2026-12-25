"""Ink maps from layers. Both readers take (31, h, w) bytes with the sheet in the middle and the text side at the higher layers (turn the stack round for the other side), and give logits."""
import os

import numpy as np
import torch
import torch.nn.functional as F

from . import engine

os.environ.setdefault('TRITON_DEFAULT_FP_FUSION', '1')      # what the compiler does anyway, said so that it does not warn


def level(x, least):
    """every window by its own middle and spread, the darkest and the brightest hundredth cut off"""
    r = x.flatten(1)[:, ::3].sort(1).values
    lo, hi, mid = (r[:, int(t * (r.shape[1] - 1))][:, None, None, None] for t in (0.01, 0.99, 0.5))
    x = torch.minimum(torch.maximum(x, lo), hi)
    spread = (x - mid).abs().flatten(1)[:, ::3].median(1).values * 1.4826
    return (x - mid) / spread.clamp(min=least)[:, None, None, None]


class Reader:
    win, step = 256, 192
    planes = ()                                       # layers that are read, counted from the sheet
    move = 0                                          # read so many layers beside the mesh, more: nearer to the text side

    def __init__(self, device, batch):
        self.device, self.batch = device, batch             # batch: windows read at the same time
        w = torch.hann_window(self.win + 2, periodic=False, device=device)[1:-1]
        self.weight = torch.outer(w, w).clamp(min=1e-4)

    def starts(self, n, lo, hi):
        """windows along one side of a map of n pixels that touch the part from lo to hi. They stand on one grid for the
        whole map and never leave it, so a part that is read alone gets the same values as in the whole"""
        last = max(n - self.win, 0)
        return [y for y in sorted({*range(0, last + 1, self.step), last}) if y < hi and y + self.win > lo]

    @torch.inference_mode()
    def __call__(self, stack, ok, at=(0, 0), whole=None, part=None):
        """logits for part (top, bottom, left, right) of a map of the size whole. stack and ok begin at the pixel at and
        hold every window that touches the part"""
        whole = whole or ok.shape
        y0, y1, x0, x1 = part or (0, whole[0], 0, whole[1])
        c, mid = self.win, stack.shape[0] // 2
        st = torch.from_numpy(np.ascontiguousarray(stack[[mid + k + self.move for k in self.planes]] * ok[None]))
        ok = F.pad(torch.from_numpy(np.ascontiguousarray(ok)), (0, max(0, c - ok.shape[1]), 0, max(0, c - ok.shape[0])))
        st = F.pad(st, (0, ok.shape[1] - st.shape[2], 0, ok.shape[0] - st.shape[1]))
        s = F.pad(ok.double().cumsum(0).cumsum(1), (1, 0, 1, 0))
        yx = [(y - at[0], x - at[1]) for y in self.starts(whole[0], y0, y1) for x in self.starts(whole[1], x0, x1)]
        yx = [(y, x) for y, x in yx if s[y + c, x + c] - s[y, x + c] - s[y + c, x] + s[y, x] > 0.02 * c * c]
        num, den = (torch.zeros(ok.shape, device=self.device) for _ in range(2))
        for i in range(0, len(yx), self.batch):
            q = yx[i:i + self.batch]
            x = torch.stack([st[:, y:y + c, z:z + c] for y, z in q]).to(self.device).float()
            m = torch.stack([ok[y:y + c, z:z + c] for y, z in q]).to(self.device)[:, None]
            mean = (x * m).sum((2, 3), keepdim=True) / m.sum((2, 3), keepdim=True).clamp(min=1)
            p = self.logits(torch.where(m, x, mean))  # beside the sheet a window takes the mean of its layer
            for (y, z), a in zip(q, p):
                num[y:y + c, z:z + c] += a * self.weight
                den[y:y + c, z:z + c] += self.weight
        e = np.s_[y0 - at[0]:y1 - at[0], x0 - at[1]:x1 - at[1]]
        return (num[e] / den[e].clamp(min=1e-6)).float().cpu().numpy()


class Large(Reader):
    """the 3D net: 16 layers, windows of 256 pixels every 192. Grey levels 0 to 200, every window set to the middle 105
    and the spread 30 first, because no two scans have the same contrast (raw: as they are in the scan)"""
    planes = tuple(range(8, -8, -1))

    def __init__(self, weights, device='cuda', batch=8, fast=True, compiled=True, raw=False):
        """compiled: a minute at the start, then twice as fast. Only without the engine"""
        super().__init__(device, batch)
        self.raw = raw
        self.net = engine.load(weights, self.batch, self.win) if fast and device == 'cuda' else None
        self.fast = self.net is not None
        if not self.fast:
            from .nets import ink_net
            self.net = ink_net(weights, device, compiled)

    def logits(self, x):
        x = (x if self.raw else 105 + 30 * level(x, 2.0)).clamp(0, 200) / 255
        if self.fast:
            return self.net(x[:, None])[:, 0]
        n = len(x)
        if self.device == 'cuda':                     # a compiled net wants one shape
            x = torch.cat([x, x[:1].expand(self.batch - n, -1, -1, -1)]).half()
            return self.net(x[:, None].contiguous(memory_format=torch.channels_last_3d))[:n, 0]
        return self.net(x[:, None])[:, 0]


class Small(Reader):
    """a planar net: 17 layers, every window by its own middle and spread, 384 pixels every 256"""
    win, step = 384, 256
    planes = tuple(range(8, -9, -1))

    def __init__(self, weights, device='cuda', batch=16):
        super().__init__(device, batch)
        from .nets import planar_net
        self.net = planar_net(weights, device)

    def logits(self, x):
        with torch.autocast('cuda', torch.bfloat16, enabled=self.device == 'cuda'):
            p = self.net(level(x, 1e-3)[:, None])
        return F.interpolate(p.float(), size=(self.win, self.win), mode='bilinear', align_corners=False)[:, 0]


def seen(r, side, stack, ok, at, whole, part):
    """what reader r gives for one side of the sheet. Down is read as one sees the sheet from there, mirrored and with the
    layers the other way round, and laid back"""
    if side == 'up':
        return r(stack, ok, at, whole, part)
    w = whole[1]
    return r(stack[::-1, :, ::-1], ok[:, ::-1], (at[0], w - at[1] - ok.shape[1]), whole, (*part[:2], w - part[3], w - part[2]))[:, ::-1]


def around(readers, whole, part, sides):
    """top, bottom, left and right of what the windows need that touch a part of the map"""
    (h, w), (y0, y1, x0, x1) = whole, part
    q = [(y, y + r.win) for r in readers for y in r.starts(h, y0, y1)]
    p = [(x, x + r.win) for r in readers for x in r.starts(w, x0, x1)] if 'up' in sides else []
    p += [(w - x - r.win, w - x) for r in readers for x in r.starts(w, w - x1, w - x0)] if 'down' in sides else []
    return min(a for a, _ in q), min(max(b for _, b in q), h), max(min(a for a, _ in p), 0), min(max(b for _, b in p), w)


def mix(large, small):
    """four parts of the 3D net, one part of each planar net"""
    parts = [large] * 4 + small if large is not None else small
    return sum(parts) / len(parts)


def ink(logits, ok):
    return np.where(ok, 1 / (1 + np.exp(-logits)), 0).astype(np.float32)
