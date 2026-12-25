"""Reads the test pages with KALAMOS.

python exam/read.py PACK OUT [--net L|S] [--weights FOLDER]

Writes OUT/NAME.npy for every page: logits times 1,000 in int16. exam/score.py takes the folder as it is.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kalamos import memory
from kalamos.read import Large, Small, mix
from kalamos.weights import find

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('pack', type=Path)
p.add_argument('out', type=Path)
p.add_argument('--net', choices=('S', 'L'), default='L')
p.add_argument('--weights')
p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
w = find(a.net, a.weights)
memory.give_back()
batch = memory.plan(a.device, a.net)[1]
small, large = [Small(f, a.device, batch['S']) for f in w['small']], Large(w['large'], a.device, batch['L']) if a.net == 'L' else None
cm2 = seconds = 0
for page in json.loads((a.pack / 'pages.json').read_text()):
    if (a.out / f'{page["name"]}.npy').exists() or not (a.pack / 'pages' / f'{page["name"]}.npz').exists():      # goes on where it stopped, reads what is here
        continue
    with np.load(a.pack / 'pages' / f'{page["name"]}.npz') as z:
        ct, ok = z['ct'], z['valid']
    t = time.time()
    m = mix(large(ct, ok) if large else None, [r(ct, ok) for r in small])
    seconds, cm2 = seconds + time.time() - t, cm2 + ok.sum() * (page['um'] * 1e-4) ** 2
    f = a.out / f'{page["name"]}.npy'
    np.save(f.with_name('part.npy'), np.round(np.clip(m, -32, 32) * 1000).astype(np.int16))
    f.with_name('part.npy').rename(f)
    print(f'{page["name"]}  {cm2:.0f} cm2, {60 * cm2 / seconds:.0f} a minute', flush=True)
