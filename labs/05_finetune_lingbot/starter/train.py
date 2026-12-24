"""第 4 步：只训练动作专家的一小部分，看它能不能学会这台没见过的机械臂。"""

import argparse
import json
import time

import torch
from safetensors.torch import save_file

from starter.data import load_dataset, make_config, make_processors
from starter.model import build_shell, device, load_action_expert, usage
from starter.paths import JOINTS, OUTPUTS
from starter.policy import Samples, add_lora, flow_loss, sample_actions, trainable


def fixed_probe(samples, idx, dev, seed=0):
    """评测用的噪声和时间步固定下来，训练前后才能直接比。"""
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(len(idx), 50, 55, generator=g).to(dev)
    t = ((torch.arange(len(idx)) + 0.5) / len(idx)).to(dev)
    return noise, t


@torch.no_grad()
def evaluate(model, samples, idx, post, bs=8, rest=0.25):
    """返回固定噪声下的损失，以及换算回原始单位的动作误差（按关节）。"""
    dev = samples.dev
    noise, t = fixed_probe(samples, idx, dev)
    losses, pred, true = [], [], []
    for i in range(0, len(idx), bs):
        t0 = time.time()
        b = samples.batch(idx[i : i + bs])
        losses.append(flow_loss(model, b, noise[i : i + bs], t[i : i + bs], "none").cpu())
        pred.append(post(sample_actions(model, b, noise[i : i + bs]).cpu()))
        true.append(post(b["action"].cpu()))
        time.sleep(rest * (time.time() - t0))
    pred, true = torch.cat(pred), torch.cat(true)
    return {"loss": torch.cat(losses).mean().item(), "mae": (pred - true).abs().mean((0, 1)), "pred": pred, "true": true}


def copy_nearest(raw_state, samples, base):
    """一个很强的笨办法：找关节姿态最像的训练帧，照抄人接下来移动了多少。完全不用模型。"""
    a, b = raw_state[samples.train], raw_state[samples.holdout]
    nearest = torch.cdist(b / raw_state.std(0), a / raw_state.std(0)).argmin(1)
    moves = base["train"]["true"] - a[:, None]
    return (moves[nearest] + b[:, None] - base["holdout"]["true"]).abs().mean((0, 1))


def report(tag, r):
    print(f"{tag}  损失 {r['loss']:.3f}  动作平均误差 {r['mae'].mean():.2f}  "
          + "  ".join(f"{j} {v:.1f}" for j, v in zip(JOINTS, r["mae"].tolist())), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rest", type=float, default=0.25, help="每步之后歇一会儿的比例，给桌面留出显卡；设 0 全速跑")
    ap.add_argument("--name", default="run")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev, t0 = device(), time.time()
    out = OUTPUTS / args.name
    out.mkdir(parents=True, exist_ok=True)

    cfg = make_config()
    model = load_action_expert(build_shell(cfg, dev), dev)
    samples = Samples(dev)
    _, post = make_processors(cfg, load_dataset().meta.stats)
    print(f"[{time.time() - t0:4.0f}s] 动作专家已加载，训练 {len(samples.train)} 帧，验证 {len(samples.holdout)} 帧", flush=True)

    base = {k: evaluate(model, samples, getattr(samples, k), post) for k in ("train", "holdout")}
    add_lora(model, args.rank)
    params = trainable(model)
    n = sum(p.numel() for p in params.values())
    total = 6_375_907_511  # 官方权重的参数总数
    print(f"可训练 {n / 1e6:.2f} M 参数，占全模型 {n / total:.3%}，其余全部冻结")
    report("训练前 训练帧", base["train"])
    report("训练前 验证帧", base["holdout"])

    before = {k: v.detach().cpu().clone() for k, v in params.items()}
    opt = torch.optim.AdamW(params.values(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    log, t1 = [], time.time()
    for step in range(1, args.steps + 1):
        t2 = time.time()
        idx = torch.randperm(len(samples.train))[: args.batch].tolist()
        b = samples.batch(sorted(idx))
        noise = torch.randn_like(b["action"])
        t = model.sample_time(len(idx), dev)
        loss = flow_loss(model, b, noise, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        opt.step()
        sched.step()
        log.append(loss.item())
        time.sleep(args.rest * (time.time() - t2))
        if step == 1:
            moved = sum((params[k].detach().cpu() != before[k]).sum().item() for k in params)
            print(f"第 1 步更新完成：损失 {loss.item():.3f}，梯度范数 {gn.item():.2f}，{moved / 1e6:.2f} M 个参数变了，"
                  f"用时 {time.time() - t1:.1f}s", flush=True)
        if step % 20 == 0:
            print(f"第 {step:4d} 步  最近 20 步损失 {sum(log[-20:]) / 20:.3f}  每步 {(time.time() - t1) / step:.2f}s", flush=True)
    train_s = time.time() - t1

    after = {k: evaluate(model, samples, getattr(samples, k), post) for k in ("train", "holdout")}
    report("训练后 训练帧", after["train"])
    report("训练后 验证帧", after["holdout"])
    save_file({k: v.detach().cpu().contiguous() for k, v in params.items()}, out / "adapter.safetensors",
              {"rank": str(args.rank)})
    torch.save({"base": base, "after": after, "log": log}, out / "predictions.pt")
    raw_state = samples.meta["raw_state"]
    hold_still = {k: (raw_state[getattr(samples, k)][:, None] - base[k]["true"]).abs().mean((0, 1)) for k in base}
    copied = copy_nearest(raw_state, samples, base).tolist()
    print(f"对照（没见过的示范）  原地不动 {hold_still['holdout'].mean():.2f}  照抄最像的训练帧 {sum(copied) / 6:.2f}")
    summary = {
        "参数": vars(args), "可训练参数": n, "训练秒数": round(train_s), "每步秒": round(train_s / args.steps, 2),
        **usage(dev),
        "结果": {k: {"训练前损失": base[k]["loss"], "训练后损失": after[k]["loss"],
                    "训练前动作误差": base[k]["mae"].tolist(), "训练后动作误差": after[k]["mae"].tolist(),
                    "原地不动的误差": hold_still[k].tolist()} for k in base},
        "照抄最像的训练帧_没见过的示范": copied,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"[{time.time() - t0:4.0f}s] 已保存到 {out.relative_to(OUTPUTS.parent)}，适配器 "
          f"{(out / 'adapter.safetensors').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
