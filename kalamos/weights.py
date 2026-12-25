"""Finds the weights, checks them and fetches them once."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from .surface import HOME

LIST = json.loads((Path(__file__).parent / 'weights.json').read_text())


def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as r:
        while b := r.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def fetch(name, want, folder, address=None):
    """FOLDER/NAME, taken from the release once and checked"""
    f = Path(folder) / name
    if not f.exists():
        if not address:
            raise SystemExit(f'kalamos: {f} is missing')
        f.parent.mkdir(parents=True, exist_ok=True)
        part = f.with_name(name + '.part')
        print('fetching', name, file=sys.stderr, flush=True)

        def show(n, block, total):                    # a line that counts up, only where somebody looks at it
            if n % max(total // block // 100, 1) == 0:
                print(f'\r{min(n * block, total) / 1e6:.0f} of {total / 1e6:.0f} MB', end='', file=sys.stderr, flush=True)

        try:
            urllib.request.urlretrieve(f'{address}/{name}', part, show if sys.stderr.isatty() else None)
        except OSError as e:                             # no connection, no such file, or it broke off
            raise SystemExit(f'kalamos: {address}/{name} did not arrive ({e}). Try again, or fetch it yourself and put it into {f.parent}')
        part.rename(f)
    got = sha(f)
    if got != want:
        raise SystemExit(f'kalamos: {f} is damaged or from another version (sha256 {got[:16]}, wanted {want[:16]}). Remove it and start again')
    return f, got


def one(name, folder):
    return fetch(name, LIST['files'][name], folder or HOME, None if folder else LIST['address'])


def find(net, folder=None):
    small = [one(n, folder) for n in LIST['small']]
    large = one(LIST['large'], folder) if net == 'L' else None
    return dict(small=[f for f, _ in small], large=large and large[0], sha256={f.name: h for f, h in small + ([large] if large else [])})
