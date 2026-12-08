"""Deux U-Net :
  - UNet : l'architecture d'origine (Ronneberger et al., 2015), réduite (32 → 256 canaux), sans
    pré-entraînement ;
  - ResNetUNet : encodeur ResNet18 pré-entraîné sur ImageNet (torchvision), décodeur U-Net.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = conv_block(cin + cskip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNet(nn.Module):
    def __init__(self, base: int = 32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.enc = nn.ModuleList([conv_block(3, c[0]), conv_block(c[0], c[1]), conv_block(c[1], c[2]), conv_block(c[2], c[3])])
        self.bottleneck = conv_block(c[3], c[3])
        self.ups = nn.ModuleList([Up(c[3], c[3], c[2]), Up(c[2], c[2], c[1]), Up(c[1], c[1], c[0]), Up(c[0], c[0], c[0])])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, s in zip(self.ups, reversed(skips)):
            x = up(x, s)
        return self.head(x)


class ResNetUNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)            # 1/2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4   # 1/4..1/32
        self.u4, self.u3 = Up(512, 256, 256), Up(256, 128, 128)
        self.u2, self.u1 = Up(128, 64, 64), Up(64, 64, 32)
        self.u0 = Up(32, 3, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        s0 = self.stem(x)
        e1 = self.l1(self.pool(s0))
        e2 = self.l2(e1)
        e3 = self.l3(e2)
        e4 = self.l4(e3)
        d = self.u4(e4, e3)
        d = self.u3(d, e2)
        d = self.u2(d, e1)
        d = self.u1(d, s0)
        d = self.u0(d, x)
        return self.head(d)


def build(name: str) -> nn.Module:
    return {"unet": lambda: UNet(), "resnet_unet": lambda: ResNetUNet(True),
            "resnet_unet_scratch": lambda: ResNetUNet(False)}[name]()


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
