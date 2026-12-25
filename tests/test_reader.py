"""Tests that need no download and no card: python tests/test_reader.py

A made up scan whose grey value says where a voxel lies, a tilted sheet through it, and small nets with random weights."""
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kalamos import memory
from kalamos.layers import cut
from kalamos.nets import Conv, InkNet, PlanarNet
from kalamos.read import Large, Small, around, seen
from kalamos.scan import Scan
from kalamos.surface import Surface
from kalamos.weights import fetch

HERE = tempfile.TemporaryDirectory(prefix='kalamos_test_')      # removes itself at the end, also when a test fails
D = Path(HERE.name)
Z, Y, X = np.meshgrid(*[np.arange(192)] * 3, indexing='ij')
CT = (20 + 0.5 * Z + 0.3 * Y + 0.2 * X).round().astype(np.uint8)


def store_v2(d):
    d.mkdir()
    (d / '.zarray').write_text(json.dumps(dict(zarr_format=2, shape=CT.shape, chunks=[64] * 3, dtype='|u1', compressor=None, fill_value=0, filters=None, order='C', dimension_separator='/')))
    for k in np.ndindex(3, 3, 3):
        f = d / '/'.join(map(str, k))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(CT[tuple(slice(64 * i, 64 * i + 64) for i in k)].tobytes())


def store_v3(d):
    """shards of 128 voxels with chunks of 32, index at the end, as the reconstructions of December 2026 are stored"""
    d.mkdir()
    sharding = dict(name='sharding_indexed', configuration=dict(chunk_shape=[32] * 3, codecs=[dict(name='bytes')], index_codecs=[dict(name='bytes'), dict(name='crc32c')], index_location='end'))
    (d / 'zarr.json').write_text(json.dumps(dict(zarr_format=3, node_type='array', shape=CT.shape, data_type='uint8', fill_value=0, chunk_grid=dict(name='regular', configuration=dict(chunk_shape=[128] * 3)), chunk_key_encoding=dict(name='default', configuration=dict(separator='/')), codecs=[sharding])))
    big = np.pad(CT, (0, 64))
    for k in np.ndindex(2, 2, 2):
        body, index = b'', b''
        for c in np.ndindex(4, 4, 4):
            q = big[tuple(slice(128 * i + 32 * j, 128 * i + 32 * j + 32) for i, j in zip(k, c))]
            index += struct.pack('<QQ', len(body), q.size) if q.any() else struct.pack('<QQ', 2 ** 64 - 1, 2 ** 64 - 1)
            body += q.tobytes() if q.any() else b''
        f = d / 'c' / '/'.join(map(str, k))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(body + index + b'\0' * 4)


def sheet(d, step=20, n=40, empty=False):
    """a plane with some tilt, one mesh point every 20 voxels of a map of 760 x 760 pixels, squeezed into the scan"""
    d.mkdir()
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    p = dict(z=90 + 0.10 * i, y=30 + 3.3 * i, x=30 + 3.3 * j)
    for k, a in p.items():
        a = a.astype(np.float32)
        if empty:
            a[10:14, 20:30] = -1
        tifffile.imwrite(d / f'{k}.tif', a)
    (d / 'meta.json').write_text(json.dumps(dict(format='tifxyz', scale=[1 / step, 1 / step])))


def test_layers():
    store_v2(D / 'v2'), store_v3(D / 'v3'), sheet(D / 'mesh'), sheet(D / 'holes', empty=True)
    f = Surface(D / 'mesh')
    p, n, ok = f.dense(0, 300, 0, 300)
    assert ok.all() and f.shape == (800, 800)
    a, papyrus = cut(Scan(D / 'v2'), f, 0, 300, 0, 300, 9, block=128)
    want = sum(w * (p[None, ..., k] + torch.arange(-4, 5)[:, None, None] * n[None, ..., k]) for k, w in enumerate((0.5, 0.3, 0.2))) + 20
    assert papyrus.all() and np.abs(a - want.numpy()).max() < 1.1, np.abs(a - want.numpy()).max()
    b, _ = cut(Scan(D / 'v3'), f, 0, 300, 0, 300, 9, block=128)
    assert (a == b).all()
    c, _ = cut(Scan(D / 'v2', memory=3e5), f, 100, 250, 60, 210, 9, block=64)
    assert (c == a[:, 100:250, 60:210]).all()
    _, papyrus = cut(Scan(D / 'v2'), Surface(D / 'holes'), 0, 400, 0, 700, 9)
    assert not papyrus[200:260, 400:580].any() and papyrus[:170, :370].all()


def test_same_map_in_tiles():
    torch.manual_seed(1)
    save_file(PlanarNet().state_dict(), D / 's.safetensors')
    r = Small(D / 's.safetensors', 'cpu', 1)
    rng = np.random.default_rng(0)
    st, ok = rng.integers(30, 200, (21, 700, 900), dtype=np.uint8), np.ones((700, 900), bool)
    ok[:90, 500:] = False
    whole = r(st, ok)
    part = r(st[:, 128:, 0:896], ok[128:, 0:896], (128, 0), ok.shape, (400, 520, 300, 410))
    assert np.abs(part - whole[400:520, 300:410]).max() < 1e-3


def test_other_side():
    """from below a sheet reads like the mirrored sheet with its layers turned round, also in tiles"""
    torch.manual_seed(1)
    save_file(PlanarNet().state_dict(), D / 'o.safetensors')
    r = Small(D / 'o.safetensors', 'cpu', 1)
    st, ok = np.random.default_rng(5).integers(30, 200, (21, 500, 900), dtype=np.uint8), np.ones((500, 900), bool)
    ok[:80, 600:] = False
    whole = seen(r, 'down', st, ok, (0, 0), ok.shape, (0, 500, 0, 900))
    assert np.abs(whole - r(np.ascontiguousarray(st[::-1, :, ::-1]), np.ascontiguousarray(ok[:, ::-1]))[:, ::-1]).max() < 1e-3
    assert np.abs(whole - r(st, ok)).max() > 1e-2
    for sides in (('down',), ('up', 'down')):
        t = 100, 260, 590, 700
        a0, a1, b0, b1 = around([r], ok.shape, t, sides)
        part = seen(r, 'down', st[:, a0:a1, b0:b1], ok[a0:a1, b0:b1], (a0, b0), ok.shape, t)
        assert np.abs(part - whole[100:260, 590:700]).max() < 1e-3


def test_convolution():
    x = torch.randn(1, 4, 8, 20, 20)
    for stride in ((1, 1, 1), (1, 2, 2), (2, 2, 2)):
        c = Conv(4, 6, 3, stride=stride, padding=1)
        assert torch.allclose(c(x), torch.nn.Conv3d.forward(c, x), atol=1e-5)
    assert InkNet().eval()(torch.rand(1, 1, 16, 32, 32)).shape == (1, 1, 32, 32)


def test_grey():
    """a scan with twice the contrast and another brightness gives the same map, unless the grey levels are taken raw"""
    a = np.random.default_rng(1).integers(0, 101, (21, 256, 256), dtype=np.uint8)
    ok = np.ones((256, 256), bool)
    for net, reader in ((InkNet, Large), (PlanarNet, Small)):
        torch.manual_seed(2)
        save_file(net().state_dict(), D / 'g.safetensors')
        r = reader(D / 'g.safetensors', 'cpu', 1)
        one, two = r(a, ok), r(2 * a + 20, ok)
        assert np.abs(one - two).max() < 1e-3, np.abs(one - two).max()
        if reader is Large:
            r.raw = True
            assert np.abs(r(a, ok) - r(2 * a + 20, ok)).max() > 1e-2


def test_depth():
    """moved by three layers: the same as a stack that is cut three layers higher"""
    torch.manual_seed(3)
    save_file(PlanarNet().state_dict(), D / 'd.safetensors')
    r = Small(D / 'd.safetensors', 'cpu', 1)
    st, ok = np.random.default_rng(3).integers(30, 200, (31, 384, 384), dtype=np.uint8), np.ones((384, 384), bool)
    want = r(st[6:], ok)                              # the middle of these 25 layers is layer 18
    r.move = 3
    assert np.abs(r(st, ok) - want).max() < 1e-4


def test_wrong_input():
    """what goes wrong is said in one sentence, not with a page of code"""
    store_v2(D / 'v2w'), sheet(D / 'good')
    z = json.loads((D / 'v2w' / '.zarray').read_text())
    (D / 'group').mkdir(), (D / 'group' / 'zarr.json').write_text(json.dumps(dict(zarr_format=3, node_type='group')))
    (D / 'u2').mkdir(), (D / 'u2' / '.zarray').write_text(json.dumps({**z, 'dtype': '<u2'}))
    sheet(D / 'empty'), [tifffile.imwrite(D / 'empty' / f'{k}.tif', np.full((40, 40), -1, np.float32)) for k in 'xyz']
    sheet(D / 'odd'), tifffile.imwrite(D / 'odd' / 'y.tif', np.ones((40, 39), np.float32))
    sheet(D / 'noscale'), (D / 'noscale' / 'meta.json').write_text('{}')
    (D / 'broken.bin').write_bytes(b'x')
    for what, word in ((lambda: fetch('nothing.bin', '', D), 'is missing'), (lambda: fetch('nothing.bin', '', D, 'http://127.0.0.1:9'), 'did not arrive'), (lambda: fetch('broken.bin', 'ab', D), 'is damaged'),
                       (lambda: Scan(D / 'nowhere'), 'no zarr level'), (lambda: Scan(D / 'group'), 'whole zarr'), (lambda: Scan(D / 'u2'), '8 bit'), (lambda: Surface(D / 'nothing'), 'is missing'),
                       (lambda: Surface(D / 'empty'), 'is empty'), (lambda: Surface(D / 'odd'), 'same size'), (lambda: Surface(D / 'noscale'), 'needs scale')):
        try:
            what()
        except SystemExit as e:
            assert str(e).startswith('kalamos: ') and word in str(e), e
        else:
            raise AssertionError(word)


def test_memory():
    tile, batch, chunks, limit = memory.plan('cpu', 'S', 12e9) if memory.available() > 16e9 else (512, {'S': 1}, 1, 12e9)
    assert tile >= 512 and batch['S'] == 1 and limit <= 12e9
    try:
        memory.plan('cpu', 'L', 2e9)
    except SystemExit as e:
        assert 'not enough memory' in str(e)
    else:
        raise AssertionError('2 GB should not be enough')
    # a job with a limit one level above its step (cgroup v2), a container with one of its own (v1), and no limit
    v2, v1, none = D / 'v2groups', D / 'v1groups', D / 'nogroups'
    (v2 / 'job' / 'step').mkdir(parents=True), (v1 / 'memory' / 'box').mkdir(parents=True), none.mkdir()
    (v2 / 'job' / 'memory.max').write_text('3000000000\n'), (v2 / 'job' / 'memory.stat').write_text('anon 1000000000\nfile 1900000000\nshmem 0\n')
    (v2 / 'job' / 'step' / 'memory.max').write_text('max\n'), (v1 / 'memory' / 'box' / 'memory.limit_in_bytes').write_text('1500000000\n')
    for root, line, want in ((v2, '0::/job/step', 2e9), (v1, '9:memory:/box', 1.5e9), (none, '0::/', None)):
        (D / 'own').write_text(line + '\n')
        got, free = memory.available(D / 'own', root), memory.psutil.virtual_memory().available
        assert got <= want if want else abs(got - free) < 2e9, (line, got)
        assert not want or free < want or got == want, (line, got)


for name, test in list(globals().items()):
    if name.startswith('test_'):
        test()
        print('passed', name[5:].replace('_', ' '), flush=True)
