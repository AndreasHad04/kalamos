"""A flattened sheet as VC3D stores it: a folder with x.tif, y.tif, z.tif (voxels of the scan) and meta.json."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import tifffile
import torch
import urllib3
from scipy import ndimage


HOME = Path(os.environ.get('KALAMOS_HOME', Path.home() / '.cache' / 'kalamos'))


def fetched(place):
    """a surface on a web server is copied once"""
    d = HOME / 'surfaces' / hashlib.sha256(place.encode()).hexdigest()[:16]
    d.mkdir(parents=True, exist_ok=True)
    for f, must in (('meta.json', True), ('x.tif', True), ('y.tif', True), ('z.tif', True), ('mask.tif', False)):
        if not (d / f).exists():
            r = urllib3.request('GET', f'{place.rstrip("/")}/{f}', timeout=urllib3.Timeout(connect=10, read=60), retries=5)
            if r.status == 200:
                (d / f'part.{f}').write_bytes(r.data)
                (d / f'part.{f}').rename(d / f)
            elif must:
                raise SystemExit(f'kalamos: {place}/{f} does not exist (answer {r.status}). A surface is a folder with x.tif, y.tif, z.tif and meta.json')
    return d


class Surface:
    def __init__(self, folder, shrink=1):
        """shrink: voxels of the mesh's scan per voxel of the level that is read (4 for level 2 of a 2.4 um scan)"""
        d = fetched(str(folder)) if str(folder).startswith(('http://', 'https://')) else Path(folder)
        for f in ('x.tif', 'y.tif', 'z.tif', 'meta.json'):
            if not (d / f).exists():
                raise SystemExit(f'kalamos: {d / f} is missing, a surface is a folder with x.tif, y.tif, z.tif and meta.json')
        meta, p = json.loads((d / 'meta.json').read_text()), [tifffile.imread(d / f'{k}.tif') for k in 'zyx']
        if 'scale' not in meta or p[0].ndim != 2 or any(k.shape != p[0].shape for k in p) or min(p[0].shape) < 2:
            raise SystemExit(f'kalamos: {folder} is no flat surface: meta.json needs scale, and x.tif, y.tif and z.tif have to be pictures of the same size')
        p = np.stack([k.astype(np.float32) for k in p], -1)
        ok = np.isfinite(p).all(-1) & (p >= 0).all(-1) & (p > 0).any(-1)       # empty points are negative or all zero
        if (d / 'mask.tif').exists():
            m = tifffile.imread(d / 'mask.tif')
            ok &= (m[..., 0] if m.ndim == 3 else m) > 0
        if not ok.any():
            raise SystemExit(f'kalamos: the surface {folder} is empty, not one of its points is filled')
        if not ok.all():                                                       # so that no edge is mixed with an empty point
            p = p[tuple(ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True))]
        n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)).astype(np.float32)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        self.p, self.n, self.ok = torch.from_numpy(p), torch.from_numpy(n), torch.from_numpy(ok[..., None])
        self.per = float(meta['scale'][0]) * shrink                            # mesh points per pixel of the map
        self.shrink = shrink
        self.shape = tuple(int(k / self.per) for k in ok.shape)

    def dense(self, y0, y1, x0, x1):
        """positions (z, y, x), normals and papyrus for every pixel of a box of the map"""
        s = (self.shrink - 1) / 2
        i, j = ((torch.arange(a, b, dtype=torch.float64) + s / self.shrink) * self.per for a, b in ((y0, y1), (x0, x1)))
        k, l = (q.floor().long().clamp(0, m - 2) for q, m in zip((i, j), self.ok.shape))
        u, v = (i - k)[:, None, None], (j - l)[None, :, None]

        def at(a):
            q = [a[k + c][:, l + e].double() for c in (0, 1) for e in (0, 1)]
            return (q[0] * (1 - u) + q[2] * u) * (1 - v) + (q[1] * (1 - u) + q[3] * u) * v

        n = at(self.n)
        return ((at(self.p) - s) / self.shrink).float(), (n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)).float(), at(self.ok)[..., 0] > 0.999
