"""第 1 步：下载一小份真实遥操作数据，并把它变成模型认识的输入。"""

import json

import torch

from starter.paths import (CAMERA_MAP, CONFIG_REPO, CONFIG_REVISION, DATA, DATASET_REPO, DATASET_REVISION,
                           HOLDOUT_EPISODES, TRAIN_EPISODES)

CHUNK = 50  # 模型一次给出 50 步动作


def slots(key):
    """灵波用 55 个固定格子放各种机器人的关节。这台机械臂只占其中 6 格：5 个关节 + 1 个夹爪。"""
    prefix = "observation.state" if key == "observation.state" else "action"
    return {
        f"{prefix}.arm.position": {"origin_keys": [{key: {"start": 0, "end": 5}}]},
        f"{prefix}.effector.position": {"origin_keys": [{key: {"start": 5, "end": 6}}]},
    }


def make_config():
    from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
    from lerobot.policies.lingbot_vla_v2.configuration_lingbot_vla_v2 import LingbotVLAV2Config  # noqa: F401 注册类型

    from starter.paths import QWEN_REPO, QWEN_REVISION

    cfg = PreTrainedConfig.from_pretrained(
        CONFIG_REPO,
        revision=CONFIG_REVISION,
        cli_overrides=[
            f"--state_slots={json.dumps(slots('observation.state'))}",
            f"--action_slots={json.dumps(slots('action'))}",
            f"--tokenizer_path={QWEN_REPO}@{QWEN_REVISION}",
            "--train_expert_only=true",
            "--device=cpu",
        ],
    )
    cfg.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(6,))
    cfg.output_features["action"] = PolicyFeature(type=FeatureType.ACTION, shape=(6,))
    return cfg


def load_dataset():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(
        DATASET_REPO,
        root=DATA / "omx_multicubes",
        revision=DATASET_REVISION,
        episodes=TRAIN_EPISODES + HOLDOUT_EPISODES,
        delta_timestamps={"action": [i / 30 for i in range(CHUNK)]},
        video_backend="pyav",
    )


def pick_frames(ds, n_train, n_holdout):
    """在每段示范里等间隔取帧。验证帧来自训练时完全没见过的那一段。"""
    ep = torch.tensor([int(x) for x in ds.hf_dataset["episode_index"]])

    def even(episodes, n):
        idx = []
        for e in episodes:
            rows = (ep == e).nonzero().flatten()[: -CHUNK]  # 末尾不足 50 步的不要
            k = n // len(episodes)
            idx += rows[torch.linspace(0, len(rows) - 1, k).long()].tolist()
        return idx

    return even(TRAIN_EPISODES, n_train), even(HOLDOUT_EPISODES, n_holdout)


def make_processors(cfg, stats):
    from lerobot.policies.lingbot_vla_v2.processor_lingbot_vla_v2 import make_lingbot_vla_v2_pre_post_processors

    return make_lingbot_vla_v2_pre_post_processors(cfg, stats)


def collate(ds, indices):
    items = [ds[i] for i in indices]
    batch = {k: torch.stack([x[k] for x in items]) for k in ("action", "observation.state")}
    for src, dst in CAMERA_MAP.items():
        batch[dst] = torch.stack([x[src] for x in items])
    batch["task"] = [x["task"] for x in items]
    return batch


def main():
    ds = load_dataset()
    files = sorted(p for p in (DATA / "omx_multicubes").rglob("*") if p.is_file() and ".cache" not in p.parts)
    print(f"{len(ds)} 帧，来自第 {TRAIN_EPISODES + HOLDOUT_EPISODES} 段示范，占用 {sum(p.stat().st_size for p in files) / 1e6:.0f} MB")
    x = ds[0]
    print("任务指令：", x["task"])
    print("当前关节：", [round(v, 1) for v in x["observation.state"].tolist()])
    print("要学的动作：", tuple(x["action"].shape), "（未来 50 步，每步 6 个数）")


if __name__ == "__main__":
    main()
