
import torch
import torch.nn as nn


def block(i, o):
    # two 3x3 convolutions, padding=1 ('same'), BatchNorm + ReLU
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """U-Net: 4 encoder levels, bottleneck, 4 decoder levels, skip connections.
    Input (B,3,H,W) with H and W divisible by 16. Output: logits (B,n_classes,H,W)."""

    def __init__(self, n_classes=5, base=32):
        super().__init__()
        f = [base, base * 2, base * 4, base * 8]
        self.enc = nn.ModuleList([block(i, o) for i, o in zip([3] + f[:-1], f)])
        self.pool = nn.MaxPool2d(2)
        self.mid = block(f[-1], base * 16)
        self.up = nn.ModuleList([nn.ConvTranspose2d(o * 2, o, 2, stride=2) for o in f[::-1]])
        self.dec = nn.ModuleList([block(o * 2, o) for o in f[::-1]])
        self.out = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = self.pool(x)
        x = self.mid(x)
        for up, dec, s in zip(self.up, self.dec, skips[::-1]):
            x = dec(torch.cat([s, up(x)], dim=1))   # skip connection
        return self.out(x)                           # logits; softmax/argmax outside
