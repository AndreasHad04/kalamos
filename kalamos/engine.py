"""The 3D net on kernels of its own (engine/, built with engine/build.sh). Only for RTX PRO 6000 Blackwell cards and only for speed: everywhere else, and when the library is not built, PyTorch reads the same maps."""
import ctypes
import sys
from pathlib import Path

import torch

from . import __version__
from .surface import HOME

# in a clone, or where engine/build.sh puts it for the installed program
PLACES = Path(__file__).resolve().parent.parent / 'engine' / 'studiofast.so', HOME / 'engine' / f'studiofast-{__version__}.so'


class Engine:
    def __init__(self, library, weights, batch, win):
        lib = ctypes.CDLL(str(library))
        lib.st_new.restype, lib.st_new.argtypes = ctypes.c_void_p, [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.st_run.restype, lib.st_run.argtypes = None, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        torch.zeros(1, device='cuda')
        self.run, self.weights, self.slow = lib.st_run, weights, None
        self.e = lib.st_new(str(weights).encode(), batch, win, 0)
        assert self.e, 'no room on the card'

    def __call__(self, x):
        x = x.float().contiguous()
        z = torch.empty(len(x), 1, *x.shape[-2:], device='cuda')
        self.run(self.e, x.data_ptr(), len(x), z.data_ptr(), torch.cuda.current_stream().cuda_stream)
        bad = ~torch.isfinite(z).flatten(1).all(1)
        if bool(bad.any()):                           # numbers too large for 16 bit, read again in 32 bit
            if self.slow is None:
                from .nets import InkNet, load_file
                self.slow = InkNet()
                self.slow.load_state_dict(load_file(str(self.weights)))
                self.slow = self.slow.eval().cuda()
            z[bad] = torch.cat([self.slow(q[None]) for q in x[bad]])
        return z


def load(weights, batch, win):
    library = next((f for f in PLACES if f.exists()), None)
    if library is None or torch.cuda.get_device_capability() != (12, 0):
        return None
    try:
        return Engine(library, weights, batch, win)
    except (AssertionError, OSError) as e:
        print('kalamos: the engine is not used:', e, file=sys.stderr, flush=True)
        return None
