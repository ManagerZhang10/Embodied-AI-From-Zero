"""所有路径和版本号都在这里，换数据集或换权重版本只改这一个文件。"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights"
CACHE = ROOT / os.environ.get("LINGBOT_CACHE", "cache")
OUTPUTS = ROOT / "outputs"

# 灵波官方基础权重，63.7 亿参数，fp32 共 25.5 GB。两个站点的分片 sha256 一致。
SHARDS = 6
SOURCES = {
    "modelscope": "https://modelscope.cn/models/Robbyant/lingbot-vla-v2-6b/resolve/master/model-{i:05d}-of-00006.safetensors",
    "huggingface": "https://huggingface.co/robbyant/lingbot-vla-v2-6b/resolve/11c703bf6a5c1f45b3b69168482da11fdbba53d7/model-{i:05d}-of-00006.safetensors",
}
SOURCE = os.environ.get("LINGBOT_SOURCE", "modelscope")

# LeRobot 转好的配置文件（只取 config.json，不下它的 25.5 GB 权重）
CONFIG_REPO = "lerobot/lingbot_vla_v2_base"
CONFIG_REVISION = "32d0a32a881c351d28b6c970ab4ecbc119d29e79"
QWEN_REPO = "Qwen/Qwen3-VL-4B-Instruct"
QWEN_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"

# 真实单臂遥操作数据，5 个关节 + 1 个夹爪，顶视和腕部两路相机
DATASET_REPO = "maximellerbach/omx_multicubes"
DATASET_REVISION = "f7e700308a7049fd3d33adaf84df6e2ece19676d"
TRAIN_EPISODES = [int(x) for x in os.environ.get("LINGBOT_TRAIN", "173,174").split(",")]
HOLDOUT_EPISODES = [175]
CAMERA_MAP = {
    "observation.images.top": "observation.images.camera_top",
    "observation.images.wrist": "observation.images.camera_wrist_left",
}
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
