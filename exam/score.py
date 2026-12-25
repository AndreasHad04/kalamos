"""Scores ink maps on the test pages.

python exam/score.py PACK A=folder B=folder ... [--json FILE]

PACK    folder with pages.json and pages/, exam/get.py fetches it whole or scroll by scroll
A, B    readers: a name and the folder with their maps, one file NAME.npy (or .tif) for every page, as large as the
        page, more means more ink. Several folders joined by + are mixed (mean of the logits). The first reader is the
        one the others are compared with

The number is the area under the ROC curve: how often a place with ink gets a higher value than a blank one. Two kinds
of labels: PHerc1447, 0306B and 0846B were labelled by hand, the other pages take the organisers' ink map of the finer
scan of the same sheet (over 150 is ink, under 60 blank, the rest does not count). Error bars: pages, or where a set has
only one or two of them blocks of 640 pixels, are drawn again 4,000 times, always the same draw for all readers. The
first number has its own error, the second is the difference to the first reader with the error of that difference.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

DRAWS, BINS, BLOCK = 4000, 2048, 640


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def load(folder, name):
    """the map as logits. uint8 and uint16 are divided by their largest value, int16 holds logits times 1,000"""
    f = Path(folder) / f'{name}.npy'
    if f.exists():
        a = np.load(f)
    else:
        import tifffile
        a = tifffile.imread(f.with_suffix('.tif'))
    if a.dtype == np.int16:
        return a.astype(np.float32) / 1000
    return logit(a.astype(np.float32) / (np.iinfo(a.dtype).max if a.dtype.kind == 'u' else 1))


def counts(v, ink, unit, edges):
    """how many ink and blank places of every unit fall between the edges"""
    q, n = np.searchsorted(edges, v, side='right'), int(unit.max()) + 1
    return [np.bincount(unit[m] * BINS + q[m], minlength=n * BINS).reshape(n, BINS).astype(np.float32) for m in (ink, ~ink)]


def auc(draw, h):
    p, z = draw @ h[0], draw @ h[1]
    with np.errstate(invalid='ignore', divide='ignore'):          # a draw without any ink is left out
        return (p * (np.cumsum(z, 1) - z / 2)).sum(1) / p.sum(1) / z.sum(1)


def draws(rng, n):
    """how often every unit is taken, first line: every unit once"""
    return np.concatenate([np.ones((1, n)), [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(DRAWS)]]).astype(np.float32)


def main():
    args = sys.argv[1:]
    file = args.pop(args.index('--json') + 1) if '--json' in args else None
    args = [a for a in args if a != '--json']
    pack, readers, table = Path(args[0]), dict(a.split('=', 1) for a in args[1:]), {}
    every = json.loads((pack / 'pages.json').read_text())
    pages = [p for p in every if (pack / 'pages' / f'{p["name"]}.npz').exists()]
    assert pages, f'no test pages in {pack}, exam/get.py fetches them'
    if len(pages) < len(every):
        print(f'{len(pages)} of {len(every)} test pages are here, the others are left out')
    first, sheets, rng = next(iter(readers)), {}, np.random.default_rng(7)
    for p in pages:                                   # pages of one sheet that was labelled by hand belong together
        sheets.setdefault((p['set'], p['volume'], p['segment'] if p['unit'] == 'blocks' else p['name']), []).append(p)
    info, sets, done = {}, {}, 0
    for (name, volume, sheet), P in sheets.items():
        V, ink, unit = {t: [] for t in readers}, [], []
        for n, p in enumerate(P):
            with np.load(pack / 'pages' / f'{p["name"]}.npz') as z:
                label = z['label']
            r, c = np.nonzero(label)
            ink.append(label[r, c] == 2)
            unit.append(n * 10 ** 6 + r // BLOCK * 1000 + c // BLOCK)
            for t, folders in readers.items():
                a = sum(load(d, p['name']) for d in folders.split('+')) / len(folders.split('+'))
                assert a.shape == label.shape, (t, p['name'], a.shape, label.shape)
                if p['labels'] != 'human':            # the fine map lies on the sheet to about a pixel
                    a = logit(gaussian_filter(1 / (1 + np.exp(-a)), 1, truncate=4))
                V[t].append(a[r, c])
            done += 1
            print(f'\r{done} of {len(pages)} pages', end='', file=sys.stderr, flush=True)
        ink, unit = np.concatenate(ink), np.unique(np.concatenate(unit), return_inverse=True)[1]
        info[sheet], part = P[0], sets.setdefault((name, volume), {}).setdefault(sheet, {})
        for t, v in V.items():
            v = np.concatenate(v)
            part[t] = counts(v, ink, unit if P[0]['unit'] == 'blocks' else 0 * unit, np.quantile(v[::7], np.linspace(0, 1, BINS + 1)[1:-1]))
    print(file=sys.stderr)
    D, S = {}, {}

    def one(names, part):
        """AUC of a set for every draw: mean over sheets with blocks drawn again, or over pages drawn again"""
        if all(info[n]['unit'] == 'blocks' for n in names):
            for n in names:
                if n not in D:
                    D[n] = draws(rng, len(part[n][first][0]))
            return {t: np.mean([auc(D[n], part[n][t]) for n in names], 0) for t in readers}
        k = tuple(info[n]['segment'] + str(info[n].get('box')) for n in names)
        if k not in D:
            D[k] = draws(rng, len(names))
            D[k] /= D[k].sum(1, keepdims=True)
        whole = lambda h: auc(np.ones((1, len(h[0])), np.float32), h)[0]
        return {t: D[k] @ [whole(part[n][t]) for n in names] for t in readers}

    new = lambda n: info[n].get('nobody_trained_on_it', False)
    kept = lambda n: not info[n]['in_kalamos_training']
    for (s, volume), part in sets.items():
        S[s, volume, 'all'] = one(sorted(part), part)
        for word, rule in (('new', new), ('kept', kept)):
            if any(map(rule, part)):
                S[s, volume, word] = one(sorted(filter(rule, part)), part)

    def show(title, rows):
        print(f'\n{title}')
        for t in readers:
            v = np.mean([x[t] for x in rows], 0)
            d = v - np.mean([x[first] for x in rows], 0)
            own, e, more = np.nanstd(v[1:]), np.nanstd(d[1:]), np.mean(d[1:][np.isfinite(d[1:])] > 0)
            table.setdefault(title, {})[t] = dict(auc=round(float(v[0]), 4), spread=round(float(own), 4), diff=round(float(d[0]), 4), error=round(float(e), 4), better=round(float(more), 3))
            print(f'  {t:28s} {v[0]:.4f} +- {own:.4f}' + ('' if t == first else f'   {d[0]:+.4f} +- {e:.4f}'))

    whole = [k for k in S if k[2] == 'all']
    for k in whole:
        show(f'{k[0]}, {k[1]} volume, {sum(p["set"] == k[0] and p["volume"] == k[1] for p in pages)} pages', [S[k]])
    scrolls = {}
    for k in S:
        if k[2] == 'new':
            scrolls.setdefault(k[0], []).append(S[k])
    if scrolls:
        show(f'Scrolls none of the readers trained on ({", ".join(scrolls)}), mean of the scrolls', [{t: np.mean([x[t] for x in v], 0) for t in readers} for v in scrolls.values()])
        if 'PHerc1447' in scrolls:
            show('PHerc1447, mean of its three volumes', scrolls['PHerc1447'])
    left = [S[k] for k in S if k[2] == 'kept' and k[0] in ('PHerc0009B', 'PHerc0343P', 'PHerc0139')]
    if left:
        show(f'Left out of the training of KALAMOS, known to the nets it started from and to Reader V5 (PHerc0009B, 0343P, 0139), {"six" if len(left) == 6 else len(left)} sets', left)
    show(f'Mean of all {len(whole)} sets', [S[k] for k in whole])
    if file:
        Path(file).write_text(json.dumps(table, indent=1))


if __name__ == '__main__':
    main()
