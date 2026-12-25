"""Measures how much memory a net takes for a number of windows: python tests/need.py DEVICE NET WINDOWS WEIGHTS [full|engine]

full: 32 bit on a CUDA card, as a stand in for a Mac's GPU. The numbers stand in kalamos/memory.py"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kalamos import memory
from kalamos.read import Large, Small

device, net, k, folder, how = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else ''
memory.keep(8e9 if device != 'cuda' else 40e9)
before, free = memory.own(), torch.cuda.mem_get_info()[0] if device == 'cuda' else 0
r = Large(folder / 'kalamos_l.safetensors', device, k, how == 'engine', False) if net == 'L' else Small(folder / 'kalamos_s_a.safetensors', device, k)
if how == 'full':
    r.net = r.net.float()
fixed = memory.own() - before if device != 'cuda' else free - torch.cuda.mem_get_info()[0]
x = torch.randint(60, 160, (k, len(r.planes), r.win, r.win), device=device).float()
top, t = [0], time.time()
if device != 'cuda':
    import threading
    def look():
        while True:
            top[0] = max(top[0], memory.own())
            time.sleep(0.01)
    threading.Thread(target=look, daemon=True).start()
with torch.inference_mode():
    if how == 'full':
        y = (x.clamp(0, 200) / 255)[:, None] if net == 'L' else (x - 110) / 30
        r.net(y if net == 'L' else y[:, None])
    else:
        r.logits(x)
if device == 'cuda':
    torch.cuda.synchronize()
seconds = time.time() - t
most = free - torch.cuda.mem_get_info()[0] if device == 'cuda' else top[0] - before
print(f'{device} {net} {how or "as shipped"}, {k} windows: loaded {fixed / 1e9:.2f} GB, most {most / 1e9:.2f} GB, first pass {seconds:.1f} s')
