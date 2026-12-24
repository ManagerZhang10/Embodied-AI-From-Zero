"""第 5 步：自查。三件事都通过，前面的结果才算数。

1. 官方的算法（骨干和动作专家一起跑）和本仓库的算法（先骨干、后专家），输出一致；
2. 从磁盘重新读回适配器，预测和训练结束时一致；
3. 冻结的权重一个数都没变。
"""

import argparse

import torch
from safetensors.torch import load_file

from starter.cache_prefix import prepare
from starter.data import load_dataset, make_config, make_processors
from starter.model import N_LAYERS, EmbeddingRows, build_shell, device, fill, load_action_expert
from starter.paths import OUTPUTS, WEIGHTS
from starter.policy import Samples, add_lora, trainable
from starter.train import evaluate


@torch.no_grad()
def two_ways(samples, k, dev):
    """同一帧算两遍：官方训练时骨干和动作专家一起跑；本仓库先跑骨干、存下 K 和 V、再跑专家。

    两遍都用 fp32。半精度下，连官方代码自己换个批大小，结果都会差 2% 左右，比不出方法对不对。"""
    from lerobot.policies.lingbot_vla_v2.model_core.utils import make_att_2d_masks

    cfg, ds = make_config(), load_dataset()
    batch = {key: v.to(dev) for key, v in prepare(ds, cfg, [samples.meta["indices"][k]]).items()}
    m = build_shell(cfg, dev)
    for name in ("vision", "queries", "heads"):
        fill(m, name, dev)
    core = m.qwenvl_with_expert
    lm, expert = core.qwenvl.model.language_model, core.qwen_expert.model
    core.qwenvl.model.visual.float()
    lm.embed_tokens = EmbeddingRows(dev)
    embs, pad, att, pos, vis, deep = m.embed_prefix(
        batch["images"], batch["img_masks"], batch["observation.language.tokens"],
        batch["observation.language.attention_mask"], image_grid_thw=batch["image_grid_thw"])
    keep = pad[0]
    embs, pad, att, pos, vis = embs[:, keep], pad[:, keep], att[:, keep], pos[:, :, keep], vis[:, keep]
    deep = [d[:, keep] for d in deep]
    core.qwenvl.model.visual.to("meta")

    noise = torch.randn(1, 50, 55, generator=torch.Generator().manual_seed(1)).to(dev)
    t = torch.tensor([0.5], device=dev)
    time_embs, suffix, spad, satt = m.embed_suffix(batch["observation.state"], (noise + batch["action"]) / 2, t)
    n = embs.shape[1]
    mask = make_att_2d_masks(torch.cat([pad, spad], 1), torch.cat([att, satt], 1))
    full_pos = m._build_full_position_ids(pos, pad, spad)
    rope = lm.rotary_emb(embs, full_pos)
    rope_a, rope_b = lm.rotary_emb(embs, full_pos[:, :, :n]), lm.rotary_emb(embs, full_pos[:, :, n:])
    joint, prefix, action = [embs, suffix], embs, suffix
    for i in range(N_LAYERS):
        fill(m, f"backbone_{i:02d}", dev)
        fill(m, f"expert_{i:02d}", dev)
        lm.layers[i].float()
        expert.layers[i].float()
        joint, _, _ = core._layer_forward(i, joint, mask, rope, None, False, False, time_embs, vis, deep)
        (prefix, _), _, past = core._layer_forward(
            i, [prefix, None], mask[:, :n, :n], rope_a, {}, True, True, None, vis, deep)
        (_, action), _, _ = core._layer_forward(
            i, [None, action], mask[:, n:], rope_b, past, True, False, time_embs, None, None)
        lm.layers[i].to("meta")
        expert.layers[i].to("meta")
    out = [m.action_out_proj(expert.norm(x)[:, -50:]) for x in (joint[1], action)]
    return ((out[0] - out[1]).abs().mean() / out[0].abs().mean()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run")
    args = ap.parse_args()
    dev = device()
    samples = Samples(dev)
    rel = two_ways(samples, samples.holdout[0], dev)
    print(f"1. 官方一起算 vs 本仓库分开算（全部 36 层，fp32）：平均相差 {rel:.5%}  {'通过' if rel < 1e-4 else '不通过'}", flush=True)

    cfg = make_config()
    model = load_action_expert(build_shell(cfg, dev), dev)
    saved = torch.load(OUTPUTS / args.name / "predictions.pt", weights_only=True)
    adapter = load_file(OUTPUTS / args.name / "adapter.safetensors")
    rank = next(v.shape[0] for k, v in adapter.items() if k.endswith(".A"))
    add_lora(model, rank)
    params = trainable(model)
    assert params.keys() == adapter.keys(), "适配器和模型对不上"
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(adapter[k])
    _, post = make_processors(cfg, load_dataset().meta.stats)
    r = evaluate(model, samples, samples.holdout, post)
    diff = (r["pred"] - saved["after"]["holdout"]["pred"]).abs().max().item()
    print(f"2. 保存后重新读回：预测最大差 {diff:.2e}  {'通过' if diff < 1e-3 else '不通过'}")

    bad = 0
    live = dict(model.named_parameters())
    for i in range(N_LAYERS):
        for k, v in load_file(WEIGHTS / f"expert_{i:02d}.safetensors").items():
            k = k.removeprefix("model.")
            if k.endswith("e_score_correction_bias"):
                continue
            for q in ("q_proj", "k_proj", "v_proj", "o_proj"):
                k = k.replace(f"self_attn.{q}.", f"self_attn.{q}.base.")
            bad += not torch.equal(live[k].cpu(), v)
    print(f"3. 冻结权重与原文件逐个比对：{bad} 个不同  {'通过' if bad == 0 else '不通过'}")
    raise SystemExit(0 if rel < 1e-4 and diff < 1e-3 and bad == 0 else 1)


if __name__ == "__main__":
    main()
