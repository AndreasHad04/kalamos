"""Layers of a scan along the normals of a sheet, one voxel apart."""
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


def cut(scan, surface, y0, y1, x0, x1, layers=21, device='cpu', block=256, threads=6):
    """bytes (layers, rows, columns) with the sheet in the middle layer, and where there is papyrus"""
    half, top = layers // 2, np.array(scan.shape)
    out, papyrus = np.zeros((layers, y1 - y0, x1 - x0), np.uint8), np.zeros((y1 - y0, x1 - x0), bool)
    off = torch.arange(layers, device=device, dtype=torch.float32) - half
    one_at_a_time = threading.Lock()

    def touched(p, n, lo, hi):
        """the chunks of a box that the layers pass through, with 3 voxels to spare"""
        c, l = torch.tensor(scan.chunk), torch.from_numpy(lo)
        first, want = l // c, np.zeros([(int(b) - 1) // s - int(a) // s + 1 for a, b, s in zip(lo, hi, scan.chunk)], bool)
        w = torch.from_numpy(want)
        for e in {*range(-half, half + 1, 3), half}:
            q = p + e * n
            a, b = (torch.minimum(torch.maximum((q + d).long(), l), torch.from_numpy(hi) - 1) // c - first for d in (-3, 3))
            for z in (a[:, 0], b[:, 0]):
                for h in (a[:, 1], b[:, 1]):
                    for v in (a[:, 2], b[:, 2]):
                        w[z, h, v] = True
        return want

    def tile(y, x):
        b, r = min(y + block, y1), min(x + block, x1)
        p, n, m = surface.dense(y, b, x, r)
        if not m.any():
            return
        p, n = p[m], n[m]
        lo = np.clip(np.floor(p.numpy().min(0)).astype(int) - half - 2, 0, top - 1)
        hi = np.clip(np.ceil(p.numpy().max(0)).astype(int) + half + 3, lo + 1, top)
        ct = torch.from_numpy(scan.box([int(v) for v in lo], [int(v) for v in hi], touched(p, n, lo, hi)))
        with one_at_a_time:
            ct, p, n = ct.to(device), (p - torch.from_numpy(lo).float()).to(device), n.to(device)
            end = torch.tensor(ct.shape, device=device) - 1
            q = torch.minimum((p[None] + off[:, None, None] * n[None]).clamp(min=0), end.float())
            i = torch.minimum(q.floor().long(), (end - 1).clamp(min=0))
            f, j = q - i, torch.minimum(i + 1, end)
            flat, sy, sx, v = ct.reshape(-1), ct.shape[1] * ct.shape[2], ct.shape[2], 0
            for z, a in ((i[..., 0], 1 - f[..., 0]), (j[..., 0], f[..., 0])):
                for h, e in ((i[..., 1], 1 - f[..., 1]), (j[..., 1], f[..., 1])):
                    for w, c in ((i[..., 2], 1 - f[..., 2]), (j[..., 2], f[..., 2])):
                        v = v + flat[z * sy + h * sx + w].float() * (a * e * c)
            v = v.round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        m = m.numpy()
        t = np.zeros((layers,) + m.shape, np.uint8)
        t[:, m] = v
        at = np.s_[y - y0:b - y0, x - x0:r - x0]
        out[(slice(None),) + at], papyrus[at] = t, m

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(lambda a: tile(*a), [(y, x) for y in range(y0, y1, block) for x in range(x0, x1, block)]))
    return out, papyrus
