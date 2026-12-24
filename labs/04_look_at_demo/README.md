# 实验 04：看懂一条真实示范

配合[第 1 章](../../docs/guide/01_看懂一条示范.md)。从真人遥操作的关节表里，找出每一次抓取。

```bash
python3 labs/04_look_at_demo/run.py --quick   # 用自带的一段数据，不联网，不装东西
python3 -m pip install pandas pyarrow
python3 labs/04_look_at_demo/run.py           # 下载完整关节表（约 4 MB），看三段
```

看输出的最后两列：指令每次想合到的位置不同，夹爪实际总停在 53.1～53.2。

试一试：

- `--episodes 0 1 2` 看别的示范。
- 把 `run.py` 里的下标 `5` 换成 `0`～`4`，看手臂关节，比较指令和实际差几帧。

数据：[maximellerbach/omx_multicubes](https://huggingface.co/datasets/maximellerbach/omx_multicubes)，Apache-2.0。`episode_175_gripper.csv` 是其中第 175 段的夹爪读数，保留两位小数。
