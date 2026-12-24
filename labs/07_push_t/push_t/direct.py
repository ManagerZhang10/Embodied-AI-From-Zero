"""Diffusion Policy：看两帧画面，从噪声里一步步走出 16 步动作，执行其中 8 步。

网络结构改写自 https://github.com/huggingface/lerobot（Apache-2.0）。权重 lerobot/diffusion_pusht（Apache-2.0）。
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

LOW, HIGH = torch.tensor([12.0, 25.0]), torch.tensor([511.0, 511.0])                              # 动作范围
SEE_LOW, SEE_HIGH = torch.tensor([13.456424, 32.938293]), torch.tensor([496.14618, 510.95789])   # 圆点位置范围
PIXEL_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
PIXEL_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
LOOK_BACK, HORIZON, EXECUTE, NOISE_LEVELS = 2, 16, 8, 100


class Pool(nn.Module):
    """把每张特征图变成一个坐标：它最关注画面里的哪个点。"""

    def __init__(self):
        super().__init__()
        self.nets = nn.Conv2d(512, 32, 1)
        y, x = torch.meshgrid(torch.linspace(-1, 1, 3), torch.linspace(-1, 1, 3), indexing="ij")
        self.register_buffer("pos_grid", torch.stack([x.flatten(), y.flatten()], 1))

    def forward(self, f):
        return (self.nets(f).flatten(2).softmax(-1) @ self.pos_grid).flatten(1)


class Eye(nn.Module):
    def __init__(self):
        super().__init__()
        norm = lambda c: nn.GroupNorm(c // 16, c)
        net = torchvision.models.resnet18(weights=None, norm_layer=norm)
        self.backbone = nn.Sequential(*list(net.children())[:-2])
        self.pool, self.out = Pool(), nn.Linear(64, 64)

    def forward(self, x):
        return F.relu(self.out(self.pool(self.backbone(x[..., 6:90, 6:90]))))


def conv(i, o):
    m = nn.Module()
    m.block = nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.GroupNorm(8, o), nn.Mish())
    return m


class Residual(nn.Module):
    """看到的东西通过缩放和平移来影响每一层。"""

    def __init__(self, i, o, cond):
        super().__init__()
        self.conv1, self.conv2 = conv(i, o), conv(o, o)
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond, 2 * o))
        self.residual_conv = nn.Conv1d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, c):
        scale, shift = self.cond_encoder(c).unsqueeze(-1).chunk(2, 1)
        return self.conv2.block(self.conv1.block(x) * scale + shift) + self.residual_conv(x)


class TimeCode(nn.Module):
    def forward(self, t):
        f = torch.exp(torch.arange(64, device=t.device) * -(math.log(10000) / 63))
        return torch.cat([(t[:, None] * f).sin(), (t[:, None] * f).cos()], -1)


class Denoiser(nn.Module):
    def __init__(self, sizes=(512, 1024, 2048), cond=128 + 132):
        super().__init__()
        self.diffusion_step_encoder = nn.Sequential(TimeCode(), nn.Linear(128, 512), nn.Mish(), nn.Linear(512, 128))
        pairs = [(2, 512), (512, 1024), (1024, 2048)]
        self.down_modules = nn.ModuleList(
            nn.ModuleList([Residual(i, o, cond), Residual(o, o, cond), nn.Conv1d(o, o, 3, 2, 1) if o != 2048 else nn.Identity()]) for i, o in pairs
        )
        self.mid_modules = nn.ModuleList([Residual(2048, 2048, cond), Residual(2048, 2048, cond)])
        self.up_modules = nn.ModuleList(
            nn.ModuleList([Residual(2 * i, o, cond), Residual(o, o, cond), nn.ConvTranspose1d(o, o, 4, 2, 1)]) for i, o in [(2048, 1024), (1024, 512)]
        )
        self.final_conv = nn.Sequential(conv(512, 512), nn.Conv1d(512, 2, 1))

    def forward(self, x, t, seen):
        c = torch.cat([self.diffusion_step_encoder(t), seen], -1)
        x, skips = x.transpose(1, 2), []
        for a, b, down in self.down_modules:
            x = b(a(x, c), c)
            skips.append(x)
            x = down(x)
        for m in self.mid_modules:
            x = m(x, c)
        for a, b, up in self.up_modules:
            x = up(b(a(torch.cat([x, skips.pop()], 1), c), c))
        return self.final_conv[1](self.final_conv[0].block(x)).transpose(1, 2)


class DirectPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb_encoder, self.unet = Eye(), Denoiser()

    @classmethod
    def load(cls, path, device):
        from safetensors.torch import load_file

        model = cls()
        weights = {k.removeprefix("diffusion."): v for k, v in load_file(path).items() if k.startswith("diffusion.")}
        model.load_state_dict(weights, strict=True)
        return model.eval().requires_grad_(False).to(device)

    def act(self, images, agents, rounds=NOISE_LEVELS, generator=None, watch=None):
        """images：每局最近两帧 96×96 画面，形状 (局, 2, 96, 96, 3)。agents：圆点位置 (局, 2, 2)。

        返回 (局, 8, 2)，每一步圆点要去的位置。
        """
        device = self.unet.final_conv[1].weight.device
        x = torch.from_numpy(np.asarray(images)).permute(0, 1, 4, 2, 3).float() / 255
        x = ((x - PIXEL_MEAN) / PIXEL_STD).to(device)
        p = (torch.as_tensor(np.asarray(agents), dtype=torch.float32) - SEE_LOW) / (SEE_HIGH - SEE_LOW) * 2 - 1
        n = len(x)
        seen = torch.cat([p.to(device), self.rgb_encoder(x.flatten(0, 1)).view(n, LOOK_BACK, -1)], -1).flatten(1)

        keep = [min(0.999, 1 - _bar((i + 1) / NOISE_LEVELS) / _bar(i / NOISE_LEVELS)) for i in range(NOISE_LEVELS)]
        signal = np.cumprod(1 - np.array(keep))
        a = torch.randn(n, HORIZON, 2, generator=generator).to(device)
        times = np.linspace(NOISE_LEVELS - 1, 0, rounds).round().astype(int)
        for j, t in enumerate(times):
            noise = self.unet(a, torch.full((n,), float(t), device=device), seen)
            now, nxt = signal[t], signal[times[j + 1]] if j + 1 < len(times) else 1.0
            clean = ((a - (1 - now) ** 0.5 * noise) / now**0.5).clamp(-1, 1)
            beta = 1 - now / nxt
            a = nxt**0.5 * beta / (1 - now) * clean + (1 - beta) ** 0.5 * (1 - nxt) / (1 - now) * a
            if j + 1 < len(times):
                a = a + ((1 - nxt) / (1 - now) * beta) ** 0.5 * torch.randn(a.shape, generator=generator).to(device)
            if watch is not None:
                watch(j, _to_table(a))
        return _to_table(a)[:, LOOK_BACK - 1 : LOOK_BACK - 1 + EXECUTE]


def _bar(t):
    return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2


def _to_table(a):
    return ((a.cpu() + 1) / 2 * (HIGH - LOW) + LOW).numpy()
