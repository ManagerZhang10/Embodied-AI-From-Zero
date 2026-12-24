# 具身智能从零开始

写给懂大模型、没碰过机器人的人。从 VLA 到世界模型，一条线讲完，再动手微调一个。

你知道 token、KV cache 和 LoRA。这个仓库从这些你已经懂的东西出发，讲清楚机器人模型在干什么，最后让你在自己的 Mac 上微调一个真的机器人模型。

[English](./README.en.md)

## 一个问题串起全部内容

> 给千问装上两只机械臂，它能干活吗？

它听得懂「把方块放进蓝色方框」，也认得出哪个是方块。还差三样东西：

- **感知**：方块离我多远，我的手在哪？
- **决策**：先干什么，再干什么？
- **动作**：每个关节该转到哪里？

## 从哪里开始

| 你有多久 | 做什么 |
|---|---|
| 1 分钟 | 跑[实验 04](./labs/04_look_at_demo/README.md)，看一条真实的机器人数据 |
| 1 小时 | 按顺序读下面五章 |
| 一个周末 | 五章，加上 [VLA 专题](./docs/vla/README.md)和[世界模型五讲](./docs/world_models/README.md)，再[微调一次灵波](./labs/05_finetune_lingbot/README.md) |

不认识的词，或者想按自己的背景挑起点，看[地图与术语](./docs/guide/00_地图与术语.md)。

## 第一部分：五章入门，每章十分钟

| 章 | 讲什么 | 你会用到的大模型知识 |
|---|---|---|
| [1. 看懂一条示范](./docs/guide/01_看懂一条示范.md) | 机器人的训练数据长什么样，动作为什么不等于结果 | 输入与标准答案 |
| [2. 感知](./docs/guide/02_感知.md) | 从「是什么」到「在哪里」 | 视觉语言模型、蒸馏 |
| [3. 决策](./docs/guide/03_决策.md) | VLA、世界模型、WAM 三条路线，差别只在遮住哪部分让模型猜 | 预训练目标 |
| [4. 动作](./docs/guide/04_动作.md) | 为什么一次出 50 步，怎么换一台机器人 | 流匹配、共用词表 |
| [5. 看演示读榜单](./docs/guide/05_看演示读榜单.md) | 看到「成功率 95%」该追问什么 | 评测 |

## 第二部分：两条线往深处走

**[VLA 专题](./docs/vla/README.md)**　看画面、读指令、直接出动作。从 OpenVLA 到 π1 和灵波，八个问题一个接一个：动作怎么变成 token，怎么又快又细，怎么不忘旧知识，怎么比示范做得更好。

**[世界模型五讲](./docs/world_models/README.md)**　先预测「这么做会怎样」。

| 讲 | 问题 | 主讲 |
|---|---|---|
| [1. 在梦里练本事](./docs/world_models/01_在梦里练本事.md) | 现实里试错太贵怎么办 | DreamerV3 |
| [2. 不画像素也能规划](./docs/world_models/02_不画像素也能规划.md) | 不画出未来，怎么想清楚下一步 | V-JEPA 2-AC |
| [3. 从录像里学会按键](./docs/world_models/03_从录像里学会按键.md) | 录像没写按了什么键，怎么学动作 | Genie |
| [4. 把电影机改成游戏机](./docs/world_models/04_把电影机改成游戏机.md) | 视频模型怎么做到实时 | Self Forcing、Matrix-Game 2.0 |
| [5. 长出一只手](./docs/world_models/05_长出一只手.md) | 会预测画面的模型，怎么开机械臂 | DreamZero、Fast-WAM |

第 5 讲是两条线汇合的地方。对第 2 讲的表征坍缩感兴趣，接着读 [JEPA 四讲](./docs/jepa_series/README.md)。

## 第三部分：三级动手

| 级别 | 做什么 | 要多久 | 需要什么 |
|---|---|---|---|
| 一 | [看懂一条真实示范](./labs/04_look_at_demo/README.md) | 1 分钟 | 任意电脑，不用装东西 |
| 二 | [绕障碍物，为什么用流匹配](./labs/06_flow_matching/README.md) | 几秒 | 任意电脑，不用装东西 |
| 二 | 世界模型小实验：[学规律](./labs/01_latent_dynamics/README.md)、[在脑内规划](./labs/02_imagination_planning/README.md)、[只预测摘要](./labs/03_jepa_latent_prediction/README.md) | 各几秒 | 任意电脑，不用装东西 |
| 三 | [微调灵波 LingBot-VLA 2.0](./labs/05_finetune_lingbot/README.md) | 约 2 小时，大半是下载 | M 系列芯片 Mac，24 GB 内存，20 GB 硬盘 |

先跑第一级，感受一下真实数据：

```bash
git clone https://github.com/ManagerZhang10/World-Models-From-Zero.git
cd World-Models-From-Zero
python3 labs/04_look_at_demo/run.py --quick
```

## 查资料

- **论文**：[阅读顺序](./docs/reading_list.md)，按目标分成五条线；[13 篇笔记](./papers)
- **其他好资料**：[哪个仓库适合什么](./docs/resources.md)
- **准备找工作**：[学习路线](./docs/roadmap/job_oriented_roadmap.md)、[面试问答](./docs/interview/world_model_interview_qa.md)

## 这里的数字从哪来

- 第 1 章和实验里的数字，都是用公开数据和公开权重在本机跑出来的，脚本就在仓库里。
- 别人论文里的数字，旁边都有原文链接。
- 实验 05 比较的是模型动作和人的动作有多接近，没有真机执行，不代表任务成功率。

## 参与和许可证

欢迎改错字、修链接、补实验，见 [CONTRIBUTING.md](./CONTRIBUTING.md)。仓库的许可证见 [LICENSE](./LICENSE)，第三方图片、数据和权重各自的许可证写在对应目录里。
