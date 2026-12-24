"""把官方模型代码搭成空壳，再按需往里填权重。

官方实现来自 LeRobot 的 lingbot_vla_v2。这里不改它的计算，只改「什么时候把哪一层放进内存」：
先在 meta 设备上建出 63.7 亿参数的空壳（不占内存），用到哪一层再读哪一层。
"""

import os
import resource
import sys

import torch
from safetensors.torch import load_file
from torch import nn

from starter.paths import QWEN_REPO, QWEN_REVISION, WEIGHTS

N_LAYERS = 36


def device():
    if os.environ.get("LINGBOT_DEVICE"):
        return torch.device(os.environ["LINGBOT_DEVICE"])
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def usage(dev):
    """进程内存峰值和显存占用，单位 GB。Mac 上两者共用同一块内存。"""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    if dev.type == "mps":
        gpu = torch.mps.driver_allocated_memory()
    else:
        gpu = torch.cuda.max_memory_reserved() if dev.type == "cuda" else 0
    return {"进程内存峰值GB": round(peak / 1e9, 1), "显存占用GB": round(gpu / 1e9, 1)}


def autocast(dev):
    """官方建议：参数 fp32，计算 bf16。"""
    return torch.autocast(device_type=dev.type, dtype=torch.bfloat16)


class EmbeddingRows(nn.Module):
    """只装了用得到的几十行词表。遇到没下载的词会直接报错，不会悄悄算错。"""

    def __init__(self, dev):
        super().__init__()
        t = load_file(WEIGHTS / "embedding_rows.safetensors")
        self.ids, self.rows = t["ids"].to(dev), t["rows"].to(dev)

    def forward(self, tokens):
        pos = torch.searchsorted(self.ids, tokens.contiguous()).clamp(max=len(self.ids) - 1)
        if not torch.equal(self.ids[pos], tokens):
            raise KeyError("指令里有没下载过的词，改了指令后请删掉 weights/embedding_rows.safetensors 重跑第 2 步")
        return self.rows[pos]


def prompt_token_ids():
    """这条任务指令经过对话模板后会用到哪些词，加上图像的开始/结束标记。"""
    import pandas as pd
    from transformers import AutoConfig, AutoTokenizer

    from starter.paths import DATA

    tasks = pd.read_parquet(DATA / "omx_multicubes/meta/tasks.parquet").index.tolist()
    tok = AutoTokenizer.from_pretrained(QWEN_REPO, revision=QWEN_REVISION)
    cfg = AutoConfig.from_pretrained(QWEN_REPO, revision=QWEN_REVISION)
    ids = {cfg.vision_start_token_id, cfg.vision_end_token_id, tok.pad_token_id}
    for t in tasks:
        text = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=False)
        ids.update(tok(text)["input_ids"])
    return sorted(ids)


def build_shell(cfg, dev):
    from lerobot.policies.lingbot_vla_v2.modeling_lingbot_vla_v2 import FlowMatchingV2

    with torch.device("meta"):
        model = FlowMatchingV2(cfg)
    model.requires_grad_(False)
    vl = model.qwenvl_with_expert.qwenvl.model
    # 旋转位置编码的频率是算出来的，权重文件里没有，要在真实设备上重建
    vl.language_model.rotary_emb = type(vl.language_model.rotary_emb)(config=vl.language_model.config).to(dev)
    vl.visual.rotary_pos_emb = type(vl.visual.rotary_pos_emb)(vl.visual.config).to(dev)
    return model.eval()


def fill(model, name, dev):
    """把一个权重文件填进空壳。"""
    state = {k.removeprefix("model."): v.to(dev) for k, v in load_file(WEIGHTS / f"{name}.safetensors").items()}
    missing = model.load_state_dict(state, strict=False, assign=True)
    if missing.unexpected_keys:
        raise RuntimeError(f"权重名对不上：{missing.unexpected_keys[:3]}")
    for k in state:
        model.get_parameter(k).requires_grad_(False) if not k.endswith("e_score_correction_bias") else None
    return len(state)


def pack_experts(experts):
    """官方代码在推理时会给 32 个专家另存一份转置后的权重，训练时每步又临时拼一份。
    这里专家全部冻结，所以只留转置后的那一份，原来的三个矩阵改成它的视图，数值不变，省约 2.7 GB。"""
    inter = experts.gate_proj.shape[1]
    gate_up = torch.cat([experts.gate_proj, experts.up_proj], dim=1).transpose(1, 2).contiguous()
    down = experts.down_proj.transpose(1, 2).contiguous()
    views = {"gate_proj": gate_up[..., :inter], "up_proj": gate_up[..., inter:], "down_proj": down}
    for name, v in views.items():
        setattr(experts, name, nn.Parameter(v.transpose(1, 2), requires_grad=False))
    experts._sparse_packed_weights = lambda: (gate_up, down)


def load_action_expert(model, dev):
    fill(model, "heads", dev)
    for i in range(N_LAYERS):
        fill(model, f"expert_{i:02d}", dev)
        pack_experts(model.qwenvl_with_expert.qwen_expert.model.layers[i].mlp.experts)
        if dev.type == "mps":
            torch.mps.empty_cache()
    return model
