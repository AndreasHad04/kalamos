"""kalamos SURFACE SCAN OUT.tif: ink on a flattened sheet.

SURFACE  a flattened sheet: folder or address with x.tif, y.tif, z.tif and meta.json (tifxyz, as VC3D writes it)
SCAN     one level of the zarr scan the sheet was traced on, folder or address, for example https://.../scan.zarr/0
OUT.tif  the ink map, 8 bit, one pixel per voxel of that level. Beside it OUT.json with everything that was used
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
import torch

from . import __version__
from . import memory
from .layers import cut
from .read import Large, Small, around, ink, mix, seen
from .scan import Scan
from .surface import Surface
from .weights import find


def main():
    p = argparse.ArgumentParser(prog='kalamos', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('surface')
    p.add_argument('scan')
    p.add_argument('out')
    p.add_argument('--net', choices=('S', 'L'), default='L', help='L: the 3D net with the two planar nets (weights CC BY-NC 4.0). S: the planar nets alone, five times faster (MIT)')
    p.add_argument('--shrink', type=int, default=1, help='voxels of the mesh per voxel of the level, 4 for level 2 of a 2.4 um scan')
    p.add_argument('--side', choices=('up', 'down', 'both'), default='up', help='up: the map shows the text the right way round. down: a mesh that shows it as in a mirror, its text lies on the other side. both writes OUT.tif and OUT.down.tif')
    p.add_argument('--depth', default='0', help='where the mesh may lie off the sheet: read it moved by so many voxels, up to 7 either way, more is nearer to the side that is read. -4,0,4 reads three times and writes OUT.depth-4.tif, OUT.tif (on the mesh) and OUT.depth+4.tif')
    p.add_argument('--box', help='only a part of the map: top,bottom,left,right in pixels')
    p.add_argument('--tile', type=int, help='pixels that are cut and read at once (default: 3072, fewer when memory is short)')
    p.add_argument('--memory', type=float, help='GB the program may hold, it ends itself above that (default: 80 percent of what is free)')
    p.add_argument('--weights', help='folder with the weights (default: downloaded once)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    p.add_argument('--no-engine', action='store_true', help='PyTorch also where the engine could run')
    p.add_argument('--raw', action='store_true', help='the 3D net gets the grey levels as they are in the scan')
    given = sys.argv[1:]
    if '--depth' in given[:-1]:                       # argparse takes -4,0,4 for an option of its own
        i = given.index('--depth')
        given[i:i + 2] = [f'--depth={given[i + 1]}']
    a = p.parse_args(given)
    depths = [int(d) for d in a.depth.split(',')]
    if max(map(abs, depths)) > 7:
        p.error('--depth goes up to 7 voxels either way')
    out = Path(a.out)
    if out.suffix.lower() not in ('.tif', '.tiff'):
        p.error(f'the map is written as a tif, {a.out} has another ending')
    out.parent.mkdir(parents=True, exist_ok=True)     # known before the reading, not after it
    if a.device == 'cpu':
        print('kalamos: no CUDA card and no Apple GPU in use, the processor reads, that is slow' + ('. --net S is several times faster there' if a.net == 'L' else ''), file=sys.stderr, flush=True)
    t0 = time.time()
    memory.give_back()
    tile, batch, chunks, limit = memory.plan(a.device, a.net, a.memory and a.memory * 1e9, a.tile)
    memory.keep(limit)
    f, scan = Surface(a.surface, a.shrink), Scan(a.scan, chunks)
    y0, y1, x0, x1 = map(int, a.box.split(',')) if a.box else (0, f.shape[0], 0, f.shape[1])
    y1, x1 = min(y1, f.shape[0]), min(x1, f.shape[1])
    if not (0 <= y0 < y1 and 0 <= x0 < x1):
        raise SystemExit(f'kalamos: the box {a.box} (top,bottom,left,right) does not lie on this sheet, it has {f.shape[0]} rows and {f.shape[1]} columns')
    w = find(a.net, a.weights)
    small = [Small(q, a.device, batch['S']) for q in w['small']]
    large = Large(w['large'], a.device, batch['L'], not a.no_engine, (y1 - y0) * (x1 - x0) > 2e7, a.raw) if a.net == 'L' else None
    sides = ('up', 'down') if a.side == 'both' else (a.side,)
    maps = {(s, d): np.zeros((y1 - y0, x1 - x0), np.uint8) for s in sides for d in depths}
    sheet = papyrus = 0
    nets = ([large] if large else []) + small
    for y in range(y0, y1, tile):
        for x in range(x0, x1, tile):                 # the map does not depend on the tiles, see Reader.starts
            t = y, min(y + tile, y1), x, min(x + tile, x1)
            a0, a1, b0, b1 = around(nets, f.shape, t, sides)
            st, ok = cut(scan, f, a0, a1, b0, b1, 31, a.device)
            here = ok[t[0] - a0:t[1] - a0, t[2] - b0:t[3] - b0]
            held = int((st[11:20, t[0] - a0:t[1] - a0, t[2] - b0:t[3] - b0].any(0) & here).sum())      # air is 0 in a masked scan
            sheet, papyrus = sheet + int(here.sum()), papyrus + held
            if not held:
                continue
            for s, d in maps:
                for r in nets:
                    r.move = d
                m = [seen(r, s, st, ok, (a0, b0), f.shape, t) for r in nets]
                maps[s, d][t[0] - y0:t[1] - y0, t[2] - x0:t[3] - x0] = np.round(ink(mix(m[0] if large else None, m[-2:]), here) * 255)
            print(f'{time.time() - t0:.0f} s, row {y}, column {x}, {scan.fetched / 1e6:.0f} MB of the scan read, {memory.own() / 1e9:.1f} GB in use', file=sys.stderr, flush=True)
    if not papyrus:
        raise SystemExit('kalamos: nothing was read, ' + ('where this sheet lies the scan is empty. Is it the scan the sheet was traced on, and is --shrink right?' if sheet else 'the sheet has no filled point in this box'))
    if papyrus < sheet / 2:
        print(f'kalamos: only {papyrus / sheet:.0%} of this sheet lies in papyrus, elsewhere the scan is empty. Is it the scan the sheet was traced on, and is --shrink right?', file=sys.stderr, flush=True)
    plain = 0 if 0 in depths else depths[0]
    for s, d in maps:
        end = ('' if s == sides[0] else f'.{s}') + ('' if d == plain else f'.depth{d:+d}')
        tifffile.imwrite(out.with_suffix(end + '.tif') if end else out, maps[s, d], compression='deflate')
    note = dict(kalamos=__version__, net=a.net, weights=w['sha256'], surface=a.surface, scan=a.scan, shrink=a.shrink, box=[y0, y1, x0, x1], sides=sides, depths=depths, engine=bool(large and large.fast), raw=a.raw, device=a.device, tile=tile, papyrus_pixels=papyrus, scan_mb=round(scan.fetched / 1e6),  seconds=round(time.time() - t0, 1))
    out.with_suffix('.json').write_text(json.dumps(note, indent=1))
    print(json.dumps({k: note[k] for k in ('net', 'engine', 'papyrus_pixels', 'seconds')}))


if __name__ == '__main__':
    main()
