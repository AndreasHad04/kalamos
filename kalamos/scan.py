"""Boxes of a scan (8 bit zarr), from a disk or straight from a web server.

Zarr v2 as the first volumes of the Vesuvius Challenge use it, and v3 with shards as in the reconstructions of December
2026 (*.vcd3d.zarr). Only the chunks that are needed are read, chunks that do not exist are air."""
import json
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import urllib3

NONE = 2 ** 64 - 1


def decoder(name, config):
    if name in (None, 'bytes'):
        return lambda b, n: b
    if name == 'vc-delta3d':
        try:
            import vc_delta3d
        except ImportError:
            raise SystemExit('kalamos: this scan needs one more package: pip install vc-delta3d (ready for Python 3.12, 3.13 and 3.14)')
        return lambda b, n: vc_delta3d.decompress(b, n)
    import numcodecs
    try:
        codec = numcodecs.get_codec({'id': name, **config})
    except (ValueError, TypeError) as e:
        raise SystemExit(f'kalamos: the scan is packed with {name}, which is not known here ({e})')
    return lambda b, n: codec.decode(b)


class Scan:
    def __init__(self, place, memory=2e9, threads=64):
        """place: the folder or address of one level, for example .../scan.zarr/0. memory: bytes of chunks that are kept"""
        self.web = str(place).startswith(('http://', 'https://'))
        self.place, self.memory = str(place).rstrip('/'), memory
        self.http = urllib3.PoolManager(maxsize=threads, retries=False, timeout=urllib3.Timeout(connect=10, read=30))
        self.kept, self.held, self.lock = OrderedDict(), 0, threading.Lock()
        self.pool, self.fetched, self.index = ThreadPoolExecutor(threads), 0, {}
        v2, v3 = self._get('.zarray'), None
        if v2 is None:
            v3 = self._get('zarr.json')
            if v3 is None:
                raise SystemExit(f'kalamos: no zarr level at {self.place}. The address has to end with the level, for example scan.zarr/0')
        z = json.loads(v2 or v3)
        if 'shape' not in z:
            raise SystemExit(f'kalamos: {self.place} is a whole zarr, the address has to end with one of its levels, for example {self.place}/0')
        self.shape, self.inner = tuple(z['shape']), None
        if v2:
            kind, c = z['dtype'], z['compressor'] or {}
            self.chunk, sep = tuple(z['chunks']), z.get('dimension_separator', '.')
            self.name = lambda k: sep.join(map(str, k))
            self.decode = decoder(c.pop('id', None), c)
        else:
            kind, codecs = z['data_type'], z['codecs']
            self.chunk = tuple(z['chunk_grid']['configuration']['chunk_shape'])
            self.name = lambda k: '/'.join(['c', *map(str, k)])
            if codecs[0]['name'] == 'sharding_indexed':
                s = codecs[0]['configuration']
                assert s.get('index_location', 'end') == 'end', 'shards with the index at their beginning are not known here'
                codecs, small = s['codecs'], tuple(s['chunk_shape'])
                self.inner, self.chunk = tuple(a // b for a, b in zip(self.chunk, small)), small
            last = codecs[-1]
            self.decode = decoder(last['name'], {k: v for k, v in last.get('configuration', {}).items() if last['name'] != 'bytes'})
        if np.dtype(kind) != np.uint8:
            raise SystemExit(f'kalamos: the scan at {self.place} has {np.dtype(kind)} values, only scans with 8 bit (uint8) can be read. The Challenge publishes every volume in 8 bit too')

    def _get(self, name, part=None):
        """a file or a part of it (first byte and length, or minus the length for its end), None when it does not exist"""
        if not self.web:
            f = Path(self.place) / name
            if not f.exists():
                return None
            with open(f, 'rb') as r:
                if part is None:
                    return r.read()
                r.seek(*((part[0],) if part[0] >= 0 else (part[0], 2)))
                return r.read(part[1])
        head = {}
        if part is not None:
            head['Range'] = f'bytes={part[0]}-{part[0] + part[1] - 1}' if part[0] >= 0 else f'bytes={part[0]}'
        for wait in (0.5, 1, 2, 5, 10, 20, None):
            try:
                r = self.http.request('GET', f'{self.place}/{name}', headers=head)
                if r.status in (403, 404):
                    return None
                if r.status in (200, 206) and len(r.data) == (part[1] if part else int(r.headers.get('Content-Length', len(r.data)))):
                    return r.data
            except urllib3.exceptions.HTTPError:
                pass
            if wait is None:
                raise SystemExit(f'kalamos: {self.place}/{name} did not arrive')
            time.sleep(wait)

    def _packed(self, k):
        if self.inner is None:
            return self._get(self.name(k))
        shard = tuple(a // n for a, n in zip(k, self.inner))
        with self.lock:
            wait = self.index.setdefault(shard, [threading.Lock(), None])
        with wait[0]:                                  # the index of a shard is read once
            if wait[1] is None:
                size = 16 * int(np.prod(self.inner)) + 4
                b = self._get(self.name(shard), (-size, size))
                wait[1] = np.full(self.inner + (2,), NONE, '<u8') if b is None else np.frombuffer(b[:-4], '<u8').reshape(self.inner + (2,))
        at, n = (int(v) for v in wait[1][tuple(a % n for a, n in zip(k, self.inner))])
        return None if at == NONE else self._get(self.name(shard), (at, n))

    def _chunk(self, k):
        with self.lock:
            if k in self.kept:
                self.kept.move_to_end(k)
                return self.kept[k]
        b, n = self._packed(k), int(np.prod(self.chunk))
        size = len(b) if b is not None else 0
        if b is not None:
            b = np.frombuffer(self.decode(b, n), np.uint8).reshape(self.chunk)
        with self.lock:
            if k not in self.kept:
                self.fetched, self.held = self.fetched + size, self.held + (n if b is not None else 0)
                self.kept[k] = b
            while self.held > self.memory and len(self.kept) > 1:
                self.held -= 0 if self.kept.popitem(last=False)[1] is None else n
        return b

    def box(self, lo, hi, want=None):
        """bytes of a box. want: which of its chunks are needed, from the one that holds lo on, the others stay 0"""
        out = np.zeros([b - a for a, b in zip(lo, hi)], np.uint8)
        if want is None:
            want = np.ones([(b - 1) // c - a // c + 1 for a, b, c in zip(lo, hi, self.chunk)], bool)
        ks = [tuple(a // c + int(i) for a, c, i in zip(lo, self.chunk, k)) for k in np.argwhere(want)]
        for k, b in zip(ks, self.pool.map(self._chunk, ks)):
            if b is None:
                continue
            s = [(max(a, i * c), min(e, i * c + c)) for a, e, i, c in zip(lo, hi, k, self.chunk)]
            out[tuple(slice(u - a, v - a) for (u, v), a in zip(s, lo))] = b[tuple(slice(u - i * c, v - i * c) for (u, v), i, c in zip(s, k, self.chunk))]
        return out
