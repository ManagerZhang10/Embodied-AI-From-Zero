"""动作专家的训练和推理，骨干部分直接读第 3 步存好的 K、V。"""

import math

import numpy as np
import torch
from torch import nn

from starter.model import N_LAYERS, autocast
from starter.paths import CACHE

HEADS = ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out")


class LoRALinear(nn.Module):
    """W x + B A x。B 从 0 开始，所以刚装上时输出和原模型一模一样。"""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    @property
    def weight(self):  # 官方代码会读 q_proj.weight.dtype
        return self.base.weight

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def add_lora(model, rank=16, alpha=16):
    for layer in model.qwenvl_with_expert.qwen_expert.model.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name), rank, alpha))
    for name in HEADS:
        getattr(model, name).requires_grad_(True)


def trainable(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


class Samples:
    def __init__(self, dev, with_backbone=True):
        self.dev = dev
        self.kv = np.load(CACHE / "kv.npy", mmap_mode="r") if with_backbone else None
        self.meta = torch.load(CACHE / "samples.pt", weights_only=True)
        self.n_train = self.meta["n_train"]
        self.train = list(range(self.n_train))
        self.holdout = list(range(self.n_train, len(self.meta["state"])))

    def batch(self, idx):
        kv = torch.from_numpy(np.ascontiguousarray(self.kv[idx])).view(torch.bfloat16).to(self.dev)
        past = {i: {"key_states": kv[:, i, 0].unflatten(-1, (8, 128)),
                    "value_states": kv[:, i, 1].unflatten(-1, (8, 128))} for i in range(N_LAYERS)}
        m = self.meta
        return {"past": past, "pos": m["prefix_position_ids"][:, idx].to(self.dev),
                "pad": torch.ones(len(idx), kv.shape[3], dtype=torch.bool, device=self.dev),
                "state": m["state"][idx].to(self.dev), "action": m["action"][idx].to(self.dev),
                "mask": m["joint_mask"][idx].to(self.dev)}


def velocity(model, b, x_t, t, cache=None):
    with autocast(x_t.device):
        return model.predict_velocity(b["state"], b["pad"], b["past"], x_t, t,
                                      prefix_position_ids=b["pos"], _denoise_cache=cache).float()


def flow_loss(model, b, noise, t, reduction="mean"):
    """官方的 L1 流匹配损失，只算这台机械臂真正有的 6 个数。"""
    tt = t[:, None, None]
    x_t = tt * noise + (1 - tt) * b["action"]
    target = noise - b["action"]
    err = (velocity(model, b, x_t, t) - target).abs() * b["mask"]
    if reduction == "none":
        return err.sum((1, 2)) / b["mask"].sum((1, 2))
    return err.sum() / b["mask"].sum()


@torch.no_grad()
def sample_actions(model, b, noise, steps=10):
    """从噪声走 10 步得到动作，和官方 sample_actions 的时间表一致。"""
    x, t, dt, cache = noise.clone(), 1.0, -1.0 / steps, {}
    for _ in range(steps):
        x = x + dt * velocity(model, b, x, torch.full((len(x),), t, device=x.device), cache)
        t += dt
    return x
