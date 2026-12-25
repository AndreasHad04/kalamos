"""The nets. The 3D net has the architecture of Studio by Priyank Aranke (MIT, see NOTICE.md), written again so that it runs in 16 bit without losing small signals: the sums of every group norm are kept in 32 bit."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


class Norm(nn.GroupNorm):
    """group norm and SiLU"""

    def __init__(self, c):
        super().__init__(math.gcd(32, c), c)

    def forward(self, x):
        b, c, g = x.shape[0], x.shape[1], self.num_groups
        y = x.reshape(b, g, c // g, *x.shape[2:]).float()
        m = y.mean((2, 3, 4, 5), keepdim=True)
        y = (y - m) * ((y * y).mean((2, 3, 4, 5), keepdim=True) - m * m + self.eps).rsqrt()
        y = y * self.weight.float().view(1, g, c // g, 1, 1, 1) + self.bias.float().view(1, g, c // g, 1, 1, 1)
        return F.silu(y).to(x.dtype).reshape(x.shape)


class Conv(nn.Conv3d):
    """on a processor PyTorch needs 5 GB for one 3 x 3 x 3 convolution of a window. Layer by layer, as flat convolutions
    over three neighbouring layers, it is 0.3 GB and the same result"""

    def forward(self, x):
        if x.device.type != 'cpu' or self.kernel_size[0] == 1:
            return super().forward(x)
        y, w = F.pad(x, (0, 0, 0, 0, 1, 1)), self.weight.flatten(1, 2)
        return torch.stack([F.conv2d(y[:, :, i:i + 3].flatten(1, 2), w, self.bias, self.stride[1:], self.padding[1:]) for i in range(0, x.shape[2], self.stride[0])], 2)


def conv(a, b, k=3, stride=1, bias=False):
    return Conv(a, b, k, stride=stride, padding=k // 2, bias=bias)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.branch = nn.Sequential(Norm(c), nn.Identity(), conv(c, c), Norm(c), nn.Identity(), nn.Identity(), conv(c, c))

    def forward(self, x):
        return x + self.branch(x)


class InkNet(nn.Module):
    """windows (n, 1, 16, h, w), text side first, values 0 to 1. Gives logits (n, 1, h, w)"""

    def __init__(self, widths=(48, 96, 192, 384, 640), down=(2, 3, 4, 5, 6), up=(3, 3, 2, 2)):
        super().__init__()
        w = widths
        self.stem = conv(1, w[0])
        self.enc = nn.ModuleList(nn.Sequential(*[Block(c) for _ in range(n)]) for c, n in zip(w, down))
        self.down = nn.ModuleList(nn.Sequential(Norm(w[i]), nn.Identity(), conv(w[i], w[i + 1], stride=(1 if i == 0 else 2, 2, 2))) for i in range(4))
        self.up = nn.ModuleList(conv(w[i + 1], w[i], 1) for i in (3, 2, 1, 0))
        self.fuse = nn.ModuleList(nn.Sequential(Norm(2 * w[i]), nn.Identity(), conv(2 * w[i], w[i], 1)) for i in (3, 2, 1, 0))
        self.dec = nn.ModuleList(nn.Sequential(*[Block(w[i]) for _ in range(n)]) for i, n in zip((3, 2, 1, 0), up))
        self.head = nn.Sequential(Norm(w[0]), nn.Identity(), conv(w[0], 1, 1, bias=True))
        self.depth_logits = nn.Parameter(torch.zeros(16))

    def forward(self, x):
        x, skips = self.stem(x), []
        for i, stage in enumerate(self.enc):
            x = stage(x)
            if i < 4:
                skips.append(x)
                x = self.down[i](x)
        for up, fuse, stage, s in zip(self.up, self.fuse, self.dec, reversed(skips)):
            x = up(F.interpolate(x, size=s.shape[-3:], mode='trilinear', align_corners=False))
            x = stage(fuse(torch.cat([x, s], 1)))
        return (self.head(x).float() * self.depth_logits.float().softmax(0)[None, None, :, None, None]).sum(2)


def ink_net(path, device, compiled=True):
    net = InkNet()
    net.load_state_dict(load_file(str(path)))
    net = net.eval().to(device)
    if device != 'cuda':
        return net.float()
    net = net.half().to(memory_format=torch.channels_last_3d)
    return torch.compile(net) if compiled else net


class Step(nn.Sequential):
    """convolution, instance norm, leaky ReLU"""

    def __init__(self, a, b, stride=1, last=True):
        super().__init__(nn.Conv2d(a, b, 3, stride=stride, padding=1), nn.InstanceNorm2d(b, affine=True), *([nn.LeakyReLU(0.01)] if last else []))


class Residual(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.body = nn.Sequential(Step(a, b, stride), Step(b, b, last=False))
        self.skip = nn.Sequential(*([nn.AvgPool2d(2)] if stride == 2 else []), *([nn.Conv2d(a, b, 1, bias=False), nn.InstanceNorm2d(b, affine=True)] if a != b else []))

    def forward(self, x):
        return F.leaky_relu(self.body(x) + self.skip(x), 0.01)


class PlanarNet(nn.Module):
    """windows (n, 1, 17, h, w), text side first. Two 3D convolutions, the depths joined by learned weights and by their maximum, then a flat U-Net. Gives logits (n, 1, h, w).
    The same build as argus-v3-ik-clean (l1t-w1n) and Rectina m6 (evilaliv3), see NOTICE.md"""

    def __init__(self, widths=(32, 64, 128, 256, 320, 320), blocks=(1, 3, 4, 6, 6, 6)):
        super().__init__()
        w = widths
        self.entry = nn.Sequential(conv(1, 16), nn.InstanceNorm3d(16, affine=True), nn.LeakyReLU(0.01), conv(16, 16), nn.InstanceNorm3d(16, affine=True), nn.LeakyReLU(0.01))
        self.depth = nn.Conv3d(16, 1, 1)
        self.stem = Step(32, w[0])
        self.enc = nn.ModuleList(nn.Sequential(Residual(w[max(i - 1, 0)], w[i], 2 if i else 1), *[Residual(w[i], w[i]) for _ in range(n - 1)]) for i, n in enumerate(blocks))
        self.up = nn.ModuleList(nn.ConvTranspose2d(w[i + 1], w[i], 2, 2) for i in (4, 3, 2, 1, 0))
        self.dec = nn.ModuleList(Step(2 * w[i], w[i]) for i in (4, 3, 2, 1, 0))
        self.head = nn.Conv2d(w[0], 1, 1)

    def forward(self, x):
        x = self.entry(x)
        a = self.depth(x).float().softmax(2)
        x = self.stem(torch.cat([(x * a).sum(2), x.amax(2)], 1).contiguous(memory_format=torch.channels_last))
        skips = []
        for stage in self.enc:
            x = stage(x)
            skips.append(x)
        for up, dec, s in zip(self.up, self.dec, skips[-2::-1]):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)


def planar_net(path, device):
    net = PlanarNet()
    net.load_state_dict(load_file(str(path)))
    return net.eval().to(device)
