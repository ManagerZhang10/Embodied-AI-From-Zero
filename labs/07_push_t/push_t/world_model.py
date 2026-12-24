"""LeWorldModel：把画面压成 192 个数，预测动作之后这 192 个数怎么变，再用它挑动作。

网络结构改写自 https://github.com/lucas-maes/le-wm（MIT）。权重 quentinll/lewm-pusht（MIT）。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# 训练数据的动作均值和标准差，出自 DINO-WM 的 pusht_dset.py，LeWorldModel 用同一份数据
MEAN, STD = np.array([-0.0087, 0.0068]), np.array([0.2019, 0.2002])
PIXEL_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
PIXEL_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
BLOCK = 5          # 每 5 步动作合成一块，模型一次往前想一块
HISTORY = 3        # 最多回看 3 帧


class Attention(nn.Module):
    def __init__(self, dim=192, heads=16, head=64):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, heads * head * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(heads * head, dim), nn.Identity())

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (y.view(b, t, self.heads, -1).transpose(1, 2) for y in self.to_qkv(self.norm(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.to_out(y.transpose(1, 2).reshape(b, t, -1))


class Feed(nn.Module):
    def __init__(self, dim=192, hidden=2048):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Identity(), nn.Linear(hidden, dim), nn.Identity())

    def forward(self, x):
        return self.net(x)


class Layer(nn.Module):
    """动作通过缩放和平移来影响每一层。"""

    def __init__(self, dim=192):
        super().__init__()
        self.attn, self.mlp = Attention(dim), Feed(dim)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c):
        s1, k1, g1, s2, k2, g2 = self.adaLN_modulation(c).chunk(6, -1)
        x = x + g1 * self.attn(self.norm1(x) * (1 + k1) + s1)
        return x + g2 * self.mlp(self.norm2(x) * (1 + k2) + s2)


class Stack(nn.Module):
    def __init__(self, dim=192, depth=6):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(Layer(dim) for _ in range(depth))

    def forward(self, x, c):
        for layer in self.layers:
            x = layer(x, c)
        return self.norm(x)


class Predictor(nn.Module):
    def __init__(self, dim=192):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, HISTORY, dim))
        self.transformer = Stack(dim)

    def forward(self, x, c):
        return self.transformer(x + self.pos_embedding[:, : x.size(1)], c)


class ActionEncoder(nn.Module):
    def __init__(self, dim=192):
        super().__init__()
        self.patch_embed = nn.Conv1d(2 * BLOCK, 10, 1)
        self.embed = nn.Sequential(nn.Linear(10, 4 * dim), nn.SiLU(), nn.Linear(4 * dim, dim))

    def forward(self, a):
        return self.embed(self.patch_embed(a.transpose(1, 2)).transpose(1, 2))


class Head(nn.Module):
    def __init__(self, dim=192):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, dim))

    def forward(self, x):
        return self.net(x.flatten(0, -2)).view(*x.shape)


class EyeLayer(nn.Module):
    def __init__(self, dim=192):
        super().__init__()
        self.before, self.after = nn.LayerNorm(dim, eps=1e-12), nn.LayerNorm(dim, eps=1e-12)
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.up, self.down = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        y = self.before(x)
        q, k, v = (f(y).view(b, n, 3, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.down(F.gelu(self.up(self.after(x))))


class Eye(nn.Module):
    """标准的 ViT-Tiny：224×224 的画面切成 256 块，读出第一个 token。"""

    def __init__(self, dim=192):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 257, dim))
        self.patch = nn.Conv2d(3, dim, 14, 14)
        self.layers = nn.ModuleList(EyeLayer(dim) for _ in range(12))
        self.norm = nn.LayerNorm(dim, eps=1e-12)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)[:, 0]


RENAME = [
    ("encoder.embeddings.cls_token", "encoder.cls"),
    ("encoder.embeddings.position_embeddings", "encoder.pos"),
    ("encoder.embeddings.patch_embeddings.projection", "encoder.patch"),
    ("encoder.encoder.layer.", "encoder.layers."),
    ("encoder.layernorm.", "encoder.norm."),
    (".attention.attention.query", ".q"),
    (".attention.attention.key", ".k"),
    (".attention.attention.value", ".v"),
    (".attention.output.dense", ".o"),
    (".intermediate.dense", ".up"),
    (".output.dense", ".down"),
    (".layernorm_before", ".before"),
    (".layernorm_after", ".after"),
]


def rename(key):
    for old, new in RENAME:
        key = key.replace(old, new)
    return key


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Eye()
        self.predictor, self.action_encoder = Predictor(), ActionEncoder()
        self.projector, self.pred_proj = Head(), Head()

    @classmethod
    def load(cls, path, device):
        model = cls()
        weights = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict({rename(k): v for k, v in weights.items()}, strict=True)
        return model.eval().requires_grad_(False).to(device)

    @property
    def device(self):
        return self.predictor.pos_embedding.device

    def see(self, images):
        """画面 → 192 个数。images 是 224×224 的 uint8 图片列表。"""
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
        x = ((x - PIXEL_MEAN) / PIXEL_STD).to(self.device)
        return self.projector(self.encoder(x))

    def imagine(self, now, actions):
        """从现在的 192 个数出发，按候选动作一块块往前想。

        now (192,)，actions (候选数, 块数, 10)。返回 (候选数, 块数, 192)。
        """
        n, steps, _ = actions.shape
        act = self.action_encoder(actions)
        seen = now.expand(n, 1, -1)
        for t in range(1, steps + 1):
            lo = max(0, t - HISTORY)
            nxt = self.pred_proj(self.predictor(seen[:, lo:t], act[:, lo:t])[:, -1:])
            seen = torch.cat([seen, nxt], 1)
        return seen[:, 1:]

    def plan(self, now, goal, blocks=5, samples=300, rounds=30, keep=30, generator=None, watch=None):
        """撒一把候选动作，留下结局最像目标的那些，围着它们再撒，反复收窄。"""
        mean = torch.zeros(blocks, 2 * BLOCK, device=self.device)
        std = torch.ones_like(mean)
        for i in range(rounds):
            noise = torch.randn(samples, *mean.shape, generator=generator).to(self.device)
            candidates = mean + std * noise
            candidates[0] = mean
            cost = (self.imagine(now, candidates)[:, -1] - goal).square().sum(-1)
            best = cost.topk(keep, largest=False).indices
            if watch is not None:
                watch(i, candidates, cost, best)
            mean, std = candidates[best].mean(0), candidates[best].std(0, correction=0)
        return mean


def to_moves(plan):
    """归一化的计划 → 每一步相对移动多少（桌面坐标）。"""
    return (plan.detach().cpu().numpy().reshape(-1, 2) * STD + MEAN) * 100
