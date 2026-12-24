# 上游来源和许可证

仓库里不放权重和上游的网络代码，`push_t/get.py` 从官方地址下载，并核对 sha256。

| 用到什么 | 来源 | 固定的版本 | 许可证 |
|---|---|---|---|
| 桌子和物理 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 的 PushT 环境 | `env.py` 是按它的参数重写的 | MIT |
| 直接出动作的权重 | [lerobot/diffusion_pusht](https://huggingface.co/lerobot/diffusion_pusht) | `046fc281b07dcb97b191aaf3d48b457347f3dabe` | Apache-2.0 |
| 它的网络结构 | [LeRobot](https://github.com/huggingface/lerobot) | `direct.py` 是精简改写版 | Apache-2.0 |
| 世界模型的权重 | [quentinll/lewm-pusht](https://huggingface.co/quentinll/lewm-pusht) | `22b330c28c27ead4bfd1888615af1340e3fe9052` | MIT |
| 它的网络结构 | [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) | `world_model.py` 是精简改写版 | MIT |
| WAM 的权重 | [UVA 官方仓库](https://github.com/ShuangLI59/unified_video_action)给出的 Google Drive | sha256 开头 `114dd771` | 见官方仓库，MIT |
| 它的网络代码 | 同上，运行时下载其中 16 个文件 | `fe3dec81af565fbb2d686072722f12340be31293` | MIT |
| 人工示范、短题和远路 | Diffusion Policy 公开的 [PushT 数据](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip)，第 20 段示范、随机抽的 50 个片段和 10 段示范的沿途状态 | `human.json`、`tasks.json`、`waypoints.json` | 见官方仓库，MIT |

世界模型的权重页没有写动作的归一化常数。这里用的常数来自 [DINO-WM](https://github.com/gaoyuezhou/dino_wm) 的 `pusht_dset.py`，两边用的是同一份训练数据。对照过：用这组常数，往前想 5 步时，预测的画面特征误差是「当作没动」的二十五分之一；不做归一化就完全对不上。

和三篇论文的作者没有关系，这里是学习用的重写。
