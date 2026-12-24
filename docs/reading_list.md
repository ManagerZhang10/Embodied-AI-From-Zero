# 论文阅读顺序

![四条路线，二十篇关键论文](assets/map.gif)

不用全读。先按目标挑一条线，每条线从上往下读，带 ★ 的是必读。

有笔记的论文在「笔记」一列，其余直接看原文。

## 线 A：想看懂和微调机器人模型

| | 论文 | 时间 | 读它是为了知道 |
|---|---|---|---|
| ★ | [Diffusion Policy](https://arxiv.org/abs/2303.04137) | 2023-03 | 为什么用生成模型来出动作，实验 07 用的模型 |
| ★ | [ACT](https://arxiv.org/abs/2304.13705) | 2023-04 | 为什么要一次输出一段动作 |
| | [RT-2](https://arxiv.org/abs/2307.15818) | 2023-07 | 动作第一次被当成语言模型的 token |
| | [Octo](https://arxiv.org/abs/2405.12213) | 2024-05 | 早期的开源通用策略，常被拿来当对照 |
| ★ | [OpenVLA](https://arxiv.org/abs/2406.09246) | 2024-06 | 最适合入门的开源 VLA |
| ★ | [π0](https://arxiv.org/abs/2410.24164) | 2024-10 | 主干加动作专家的标准结构 |
| | [FAST](https://arxiv.org/abs/2501.09747) | 2025-01 | 动作的分词器 |
| | [π0.5](https://arxiv.org/abs/2504.16054) | 2025-04 | 怎么在没见过的家里干活 |
| ★ | [Knowledge Insulation](https://arxiv.org/abs/2505.23705) | 2025-05 | 接动作专家时怎么不伤主干 |
| | [SmolVLA](https://arxiv.org/abs/2506.01844) | 2025-06 | 小模型怎么做 |
| | [Real-Time Chunking](https://arxiv.org/abs/2506.07339) | 2025-06 | 推理慢的时候手怎么不停顿 |
| | [π\*0.6](https://arxiv.org/abs/2511.14759) | 2025-11 | 机器人怎么从自己的经验里进步 |
| ★ | [LingBot-VLA 2.0](https://arxiv.org/abs/2607.06403) | 2026-07 | 实验 05 用的模型 |

配套正文：[VLA 专题](vla/README.md)

## 线 B：想搞懂世界模型

| | 论文 | 时间 | 读它是为了知道 | 笔记 |
|---|---|---|---|---|
| ★ | [World Models](https://arxiv.org/abs/1803.10122) | 2018-03 | 这个词在深度学习里的起点 | [有](../papers/2018_world_models/note.md) |
| | [PlaNet](https://arxiv.org/abs/1811.04551) | 2018-11 | 在压缩后的状态里做规划 | [有](../papers/2019_planet/note.md) |
| | [MuZero](https://arxiv.org/abs/1911.08265) | 2019-11 | 只学对决策有用的部分 | [有](../papers/2019_muzero/note.md) |
| ★ | [DreamerV3](https://arxiv.org/abs/2301.04104) | 2023-01 | 在想象里练策略 | [有](../papers/2023_dreamerv3/note.md) |
| | [TD-MPC2](https://arxiv.org/abs/2310.16828) | 2023-10 | 连续控制里的规划 | [有](../papers/2024_tdmpc2/note.md) |
| ★ | [Genie](https://arxiv.org/abs/2402.15391) | 2024-02 | 从没有标签的录像里学动作 | [有](../papers/2024_genie/note.md) |
| | [DIAMOND](https://arxiv.org/abs/2405.12399) | 2024-05 | 用扩散模型当世界模型 | |
| | [GameNGen](https://arxiv.org/abs/2408.14837) | 2024-08 | 神经网络实时跑 DOOM | |
| ★ | [Self Forcing](https://arxiv.org/abs/2506.08009) | 2025-06 | 视频模型怎么做到实时 | |
| | [Matrix-Game 2.0](https://arxiv.org/abs/2508.13009) | 2025-08 | 怎么把键盘鼠标接进去 | |
| | [LingBot-World](https://arxiv.org/abs/2601.20540) | 2026-01 | 开源的实时交互世界模型 | |

配套正文：[世界模型五讲](world_models/README.md)

## 线 C：表征预测，JEPA

| | 论文 | 时间 | 读它是为了知道 | 笔记 |
|---|---|---|---|---|
| ★ | [I-JEPA](https://arxiv.org/abs/2301.08243) | 2023-01 | 预测特征、不预测像素 | [有](../papers/2023_ijepa/note.md) |
| | [V-JEPA](https://arxiv.org/abs/2404.08471) | 2024-02 | 搬到视频上 | |
| ★ | [V-JEPA 2](https://arxiv.org/abs/2506.09985) | 2025-06 | 用特征预测来开机械臂 | [有](../papers/2025_vjepa2/note.md) |
| | [LeJEPA](https://arxiv.org/abs/2511.08544) | 2025-11 | 怎么防止表征坍缩 | [四讲第 1 讲](jepa_series/01_jepa_and_collapse.md) |
| ★ | [LeWorldModel](https://arxiv.org/abs/2603.19312) | 2026-03 | 从像素端到端训练的小模型，实验 07 用的模型 | [四讲第 2 讲](jepa_series/02_leworldmodel.md) |
| | [RoboJEPA](https://arxiv.org/abs/2610.10515) | 2026-10 | 放大之后会怎样 | |

配套正文：[JEPA 四讲](jepa_series/README.md)

## 线 D：两边汇合，WAM

| | 论文 | 时间 | 读它是为了知道 |
|---|---|---|---|
| | [UniPi](https://arxiv.org/abs/2302.00111) | 2023-01 | 先画视频，再读出动作 |
| ★ | [UVA](https://arxiv.org/abs/2503.00200) | 2025-02 | 动作和画面一起学，用时可以只出动作，实验 07 用的模型 |
| | [Ctrl-World](https://arxiv.org/abs/2510.10125) | 2025-10 | 给机器人操作用的可控世界模型 |
| | [Motus](https://arxiv.org/abs/2512.13030) | 2025-12 | 统一几种模型的尝试 |
| | [Cosmos Policy](https://arxiv.org/abs/2601.16163) | 2026-01 | 直接微调视频模型来控制 |
| ★ | [LingBot-VA](https://arxiv.org/abs/2601.21998) | 2026-01 | 先想一半画面，再出动作 |
| ★ | [DreamZero](https://arxiv.org/abs/2602.15922) | 2026-02 | 画面和动作一起去噪 |
| ★ | [Fast-WAM](https://arxiv.org/abs/2603.16666) | 2026-03 | 干活时到底要不要画未来 |
| | [Cosmos 3](https://arxiv.org/abs/2606.02800) | 2026-06 | 语言、图像、视频、声音、动作放进一个模型 |
| | [LingBot-VA 2.0](https://arxiv.org/abs/2607.08639) | 2026-07 | 不借现成的视频模型，从头为机器人做 |

## 线 E：怎么评测

| 论文 | 时间 | 读它是为了知道 |
|---|---|---|
| [LongBench](https://arxiv.org/abs/2604.16788) | 2026-04 | 真机上的长任务怎么测 |
| [RoboDojo](https://arxiv.org/abs/2607.04434) | 2026-07 | 仿真和真机放在一起测 |
| [LIBERO-RECOVER](https://arxiv.org/abs/2609.05178) | 2026-09 | 失败之后能不能救回来 |

配套正文：[怎么看懂演示和榜单](guide/05_看演示读榜单.md)

## 想看全景

- [World Model for Robot Learning: A Comprehensive Survey](https://arxiv.org/abs/2605.00080)，2026-04，从机器人学习的角度整理世界模型

时间按 arXiv 首次提交。仓库里已有的 13 篇笔记见 [papers](../papers) 和[索引](../data/papers.yaml)。
