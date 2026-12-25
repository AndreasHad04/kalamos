"""What is free, what a run needs, and a limit the program keeps by itself."""
import ctypes
import os
import sys
import threading
import time

import psutil
import torch

GB = 1e9
TILES = 3072, 2048, 1024, 512


def own():
    """memory this program holds. On a Mac compressed and swapped parts count too"""
    if sys.platform == 'darwin':
        b = (ctypes.c_uint64 * 64)()
        if ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage(os.getpid(), 2, ctypes.byref(b)) == 0:
            return b[9]
    return psutil.Process().memory_info().rss


def keep(limit):
    """ends the program when it holds more than limit bytes"""
    def look():
        while True:
            n = own()
            if n > limit:
                print(f'kalamos: stopped. It held {n / GB:.1f} GB and the limit is {limit / GB:.1f} GB. Try --net S, a smaller --tile, or a higher --memory', file=sys.stderr, flush=True)
                os._exit(3)
            time.sleep(0.2)
    threading.Thread(target=look, daemon=True).start()


# memory of a net in bytes: loaded, and for every window that is read at the same time (measured with tests/need.py)
NETS = {('cuda', 'L'): (1.2e9, 2.4e9), ('cuda', 'S'): (0.6e9, 1.3e9), ('mps', 'L'): (1.2e9, 4.0e9), ('mps', 'S'): (0.6e9, 3.2e9), ('cpu', 'L'): (0.9e9, 5.0e9), ('cpu', 'S'): (0.4e9, 1.6e9)}
MOST = {('cuda', 'L'): 8, ('cuda', 'S'): 16, ('mps', 'L'): 2, ('mps', 'S'): 4, ('cpu', 'L'): 1, ('cpu', 'S'): 1}


def plan(device, net, limit=None, tile=None, rim=384, layers=31):
    """tile, windows at once for both nets, bytes for chunks of the scan, limit. Ends with a plain sentence when it cannot work"""
    free = psutil.virtual_memory().available
    limit = min(limit or 1e18, 0.8 * free)
    base, room = 0.7e9, limit
    batch = {}
    nets = ('L', 'S') if net == 'L' else ('S',)
    card = torch.cuda.mem_get_info()[0] if device == 'cuda' else 0
    fixed = sum(NETS[device, n][0] for n in nets)      # the nets work one after the other, but all stay loaded
    for n in nets:
        b, k = NETS[device, n][1], MOST[device, n]
        have = card * 0.85 if device == 'cuda' else limit - base - 0.5e9
        while k > 1 and fixed + k * b > have:
            k //= 2
        if fixed + k * b > have:
            need, room = (fixed + b, have) if device == 'cuda' else (fixed + b + base + 0.5e9, limit)
            raise SystemExit(f'kalamos: not enough memory. Net {net} needs {need / GB:.1f} GB{" on the card" if device == "cuda" else ""}, {room / GB:.1f} GB can be used. Close other programs' + (' or take --net S' if net == 'L' else ''))
        batch[n] = k
    if device != 'cuda':
        room -= fixed + max(batch[n] * NETS[device, n][1] for n in nets)
    for t in (tile,) if tile else TILES:
        block = (t + 2 * rim) ** 2 * (2 * layers + 24)
        if base + block + 0.3e9 < room:
            return t, batch, min(4e9, max(0.25e9, (room - base - block) / 2)), limit
    raise SystemExit(f'kalamos: not enough memory. A tile of {t} pixels needs about {(limit - room + base + block + 0.3e9) / GB:.1f} GB, {limit / GB:.1f} GB can be used. Close other programs' + (' or take a smaller --tile' if tile else ''))
