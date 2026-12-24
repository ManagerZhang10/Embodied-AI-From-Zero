# 具身智能从零开始

写给懂大模型、没碰过机器人的人。

你知道 token、KV cache 和 LoRA。这个仓库从这些你已经懂的东西出发，讲清楚机器人模型在干什么，最后让你在自己的 Mac 上微调一个真的机器人模型。

[English](./README.en.md)

## 一个问题串起全部内容

> 给千问装上两只机械臂，它能干活吗？

它听得懂「把方块放进蓝色方框」，也认得出哪个是方块。还差三样东西：

- **感知**：方块离我多远，我的手在哪？
- **决策**：先干什么，再干什么？
- **动作**：每个关节该转到哪里？

## 五章，每章十分钟

| 章 | 讲什么 | 你会用到的大模型知识 |
|---|---|---|
| [1. 看懂一条示范](./docs/guide/01_看懂一条示范.md) | 机器人的训练数据长什么样，动作为什么不等于结果 | 输入与标准答案 |
| [2. 感知](./docs/guide/02_感知.md) | 从「是什么」到「在哪里」 | 视觉语言模型、蒸馏 |
| [3. 决策](./docs/guide/03_决策.md) | VLA、世界模型、WAM 三条路线，差别只在遮住哪部分让模型猜 | 预训练目标 |
| [4. 动作](./docs/guide/04_动作.md) | 为什么一次出 50 步，怎么换一台机器人 | 流匹配、共用词表 |
| [5. 看演示读榜单](./docs/guide/05_看演示读榜单.md) | 看到「成功率 95%」该追问什么 | 评测 |

## 三级动手

| 级别 | 做什么 | 要多久 | 需要什么 |
|---|---|---|---|
| 一 | [看懂一条真实示范](./labs/04_look_at_demo/README.md) | 1 分钟 | 任意电脑，不用装东西 |
| 二 | 世界模型小实验：[学规律](./labs/01_latent_dynamics/README.md)、[在脑内规划](./labs/02_imagination_planning/README.md)、[只预测摘要](./labs/03_jepa_latent_prediction/README.md) | 各几秒 | 任意电脑，不用装东西 |
| 三 | [微调灵波 LingBot-VLA 2.0](./labs/05_finetune_lingbot/README.md) | 约 2 小时，大半是下载 | M 系列芯片 Mac，24 GB 内存，20 GB 硬盘 |

先跑第一级，感受一下真实数据：

```bash
git clone https://github.com/ManagerZhang10/World-Models-From-Zero.git
cd World-Models-From-Zero
python3 labs/04_look_at_demo/run.py --quick
```

## 想深入

- **世界模型和 JEPA**：[JEPA 四讲](./docs/jepa_series/README.md)，从表征坍缩讲到 SADL
- **论文**：[清单](./data/papers.yaml)和 [13 篇笔记](./papers)，从 World Models、Dreamer、MuZero 到 V-JEPA 2、Cosmos
- **准备找工作**：[学习路线](./docs/roadmap/job_oriented_roadmap.md)、[面试问答](./docs/interview/world_model_interview_qa.md)

## 这里的数字从哪来

- 第 1 章和三级实验里的数字，都是用公开数据和公开权重在本机跑出来的，脚本就在仓库里。
- 别人论文里的数字，旁边都有原文链接。
- 实验三比较的是模型动作和人的动作有多接近，没有真机执行，不代表任务成功率。

## 参与和许可证

欢迎改错字、修链接、补实验，见 [CONTRIBUTING.md](./CONTRIBUTING.md)。仓库的许可证见 [LICENSE](./LICENSE)，第三方图片、数据和权重各自的许可证写在对应目录里。
