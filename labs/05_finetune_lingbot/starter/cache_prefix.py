"""第 3 步：让冻结的视觉语言骨干把每一帧看一遍，把结果存下来。

灵波的动作专家每一层都会去读骨干同一层的 K 和 V（就是大模型推理里的 KV cache）。
骨干看不到动作，所以只要骨干不训练，同一帧的 K、V 永远不变，算一次存盘就够了。
44 亿参数的骨干一层一层放进内存，算完一层丢一层，内存只占 1～2 GB。
"""

import argparse
import json
import time

import numpy as np
import torch
from lerobot.policies.lingbot_vla_v2.model_core.utils import make_att_2d_masks

from starter.data import collate, load_dataset, make_config, make_processors, pick_frames
from starter.model import N_LAYERS, EmbeddingRows, autocast, build_shell, device, fill, usage
from starter.paths import CACHE


def prepare(ds, cfg, indices):
    pre, _ = make_processors(cfg, ds.meta.stats)
    parts = [pre(collate(ds, indices[i : i + 8])) for i in range(0, len(indices), 8)]
    keys = ["images", "img_masks", "image_grid_thw", "observation.language.tokens",
            "observation.language.attention_mask", "observation.state", "action", "joint_mask"]
    return {k: torch.cat([p[k].cpu() for p in parts]) for k in keys}


@torch.no_grad()
def embed(model, batch, dev):
    """图像过视觉塔，和指令、查询 token 拼成一条序列（官方 embed_prefix）。"""
    out = []
    n = len(batch["images"])
    for i in range(0, n, 4):
        b = {k: v[i : i + 4].to(dev) for k, v in batch.items()}
        with autocast(dev):
            r = model.embed_prefix(b["images"].to(torch.bfloat16), b["img_masks"], b["observation.language.tokens"],
                                   b["observation.language.attention_mask"], image_grid_thw=b["image_grid_thw"])
        embs, pad, att, pos, vis, deep = r
        out.append((embs.cpu(), pad.cpu(), att.cpu(), pos.cpu(), vis.cpu(), [d.cpu() for d in deep]))
    embs, pad, att, vis = (torch.cat([o[j] for o in out]) for j in (0, 1, 2, 4))
    pos = torch.cat([o[3] for o in out], dim=1)
    deep = [torch.cat([o[5][l] for o in out]) for l in range(len(out[0][5]))]
    # 补齐用的空位和不存在的第三路相机本来就被屏蔽，直接去掉
    keep = pad[0]
    assert (pad == keep).all(), "同一条指令、同样的相机，有效位置应当一致"
    return embs[:, keep], att[:, keep], pos[:, :, keep], vis[:, keep], [d[:, keep] for d in deep]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=64)
    ap.add_argument("--holdout", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    dev, t0 = device(), time.time()

    cfg, ds = make_config(), load_dataset()
    train, holdout = pick_frames(ds, args.train, args.holdout)
    batch = prepare(ds, cfg, train + holdout)
    print(f"[{time.time() - t0:5.0f}s] 取出 {len(train)} 帧训练、{len(holdout)} 帧验证", flush=True)

    model = build_shell(cfg, dev)
    fill(model, "vision", dev)
    fill(model, "queries", dev)
    vl = model.qwenvl_with_expert
    vl.qwenvl.model.language_model.embed_tokens = EmbeddingRows(dev)
    embs, att, pos, vis, deep = embed(model, batch, dev)
    vl.qwenvl.model.visual.to("meta")
    n, length = embs.shape[:2]
    print(f"[{time.time() - t0:5.0f}s] 视觉塔完成，每帧 {length} 个 token", flush=True)

    # [帧, 层, K/V, token, 8 头 x 128]，bf16 用 int16 存
    shape = (n, N_LAYERS, 2, length, 1024)
    kv = np.lib.format.open_memmap(CACHE / "kv.part.npy", mode="w+", dtype=np.int16, shape=shape)
    mask = make_att_2d_masks(torch.ones(1, length, dtype=torch.bool), att[:1]).to(dev)
    layers = vl.qwenvl.model.language_model.layers
    hidden = embs
    for i in range(N_LAYERS):
        fill(model, f"backbone_{i:02d}", dev)
        nxt = []
        for s in range(0, n, args.batch):
            e = min(s + args.batch, n)
            h = hidden[s:e].to(dev)
            rope = vl.qwenvl.model.language_model.rotary_emb(h, pos[:, s:e].to(dev))
            with autocast(dev):
                (h, _), _, past = vl._layer_forward(
                    i, [h, None], mask.expand(e - s, -1, -1), rope, {}, True, True, None,
                    vis[s:e].to(dev), [d[s:e].to(dev) for d in deep])
            for j, name in enumerate(("key_states", "value_states")):
                x = past[i][name].flatten(2).to(torch.bfloat16)
                kv[s:e, i, j] = x.cpu().view(torch.int16).numpy()
            nxt.append(h.cpu())
        hidden = torch.cat(nxt)
        layers[i].to("meta")
        if dev.type == "mps":
            torch.mps.empty_cache()
        if i % 6 == 5:
            print(f"[{time.time() - t0:5.0f}s] 骨干第 {i + 1}/{N_LAYERS} 层", flush=True)
    assert torch.isfinite(hidden).all(), "骨干输出出现 NaN 或 Inf"
    kv.flush()
    (CACHE / "kv.part.npy").rename(CACHE / "kv.npy")
    torch.save({"state": batch["observation.state"], "action": batch["action"], "joint_mask": batch["joint_mask"],
                "prefix_position_ids": pos, "n_train": len(train), "indices": train + holdout,
                "episode": [int(ds.hf_dataset[i]["episode_index"]) for i in train + holdout],
                "frame": [int(ds.hf_dataset[i]["frame_index"]) for i in train + holdout],
                "raw_state": torch.stack([ds.hf_dataset[i]["observation.state"] for i in train + holdout]),
                }, CACHE / "samples.pt")
    info = {"秒": round(time.time() - t0), "帧数": n, "每帧token": length,
            "缓存GB": round((CACHE / "kv.npy").stat().st_size / 1e9, 2),
            **usage(dev)}
    (CACHE / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print("完成", info)


if __name__ == "__main__":
    main()
