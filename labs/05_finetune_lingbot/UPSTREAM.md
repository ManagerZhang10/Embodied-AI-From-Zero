# 上游来源和许可证

本仓库的代码按 Apache-2.0 发布。仓库里不含任何权重、数据或视频，下面这些都在运行时从官方地址下载。

| 用到什么 | 来源 | 固定的版本 | 许可证 |
|---|---|---|---|
| 灵波基础权重 LingBot-VLA 2.0 6B | [robbyant/lingbot-vla-v2-6b](https://huggingface.co/robbyant/lingbot-vla-v2-6b)，[魔搭镜像](https://modelscope.cn/models/Robbyant/lingbot-vla-v2-6b) | `11c703bf6a5c1f45b3b69168482da11fdbba53d7` | 见官方[代码仓库](https://github.com/Robbyant/lingbot-vla-v2)，Apache-2.0 |
| 模型代码与配置 | [LeRobot](https://github.com/huggingface/lerobot) 的 `lingbot_vla_v2`，[lerobot/lingbot_vla_v2_base](https://huggingface.co/lerobot/lingbot_vla_v2_base) | `e536ac5e4b6f692a05f69b40078ea16ce2faa8fd`，`32d0a32a881c351d28b6c970ab4ecbc119d29e79` | Apache-2.0 |
| 分词器和图像预处理 | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | Apache-2.0 |
| 示范数据 | [maximellerbach/omx_multicubes](https://huggingface.co/datasets/maximellerbach/omx_multicubes) | `f7e700308a7049fd3d33adaf84df6e2ece19676d` | Apache-2.0 |

- 魔搭和 Hugging Face 上的 6 个权重分片 sha256 逐个相同（2026-12-23 核对）。魔搭地址没有版本固定功能，以上面的 Hugging Face 版本为准。
- 本仓库不下载灵波训练时用的深度和视频教师模型。其中视频教师来自 DINOv3，有单独的许可条款，要做完整训练时请先看官方说明。
- 论文：LingBot-VLA 2.0，[arXiv 2607.06403](https://arxiv.org/abs/2607.06403)。
- 本仓库是个人学习项目，与蚂蚁灵波、Hugging Face、通义千问官方无关。
