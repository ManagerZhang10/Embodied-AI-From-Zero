#!/usr/bin/env python3
"""看懂一条真实的机器人示范：下载关节表，找出每一次抓取。

第一次运行会从 Hugging Face 下载约 4 MB。加 --quick 用仓库自带的一小段数据，不联网，不需要装任何东西。
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
SAMPLE = HERE / "episode_175_gripper.csv"
URL = (
    "https://huggingface.co/datasets/maximellerbach/omx_multicubes/resolve/"
    "f7e700308a7049fd3d33adaf84df6e2ece19676d/data/chunk-000/file-000.parquet"
)
FPS = 30
CLOSED = 53.0  # 指令低于这个读数，算「想合上」

Row = tuple[int, float, float]  # 帧号，夹爪指令，夹爪实际


def load_sample() -> dict[int, list[Row]]:
    with SAMPLE.open(encoding="utf-8") as f:
        rows = [(int(r["frame"]), float(r["action"]), float(r["state"])) for r in csv.DictReader(f)]
    return {175: rows}


def load_full(episodes: list[int]) -> dict[int, list[Row]]:
    try:
        import pandas as pd
    except ImportError:
        raise SystemExit("需要 pandas 和 pyarrow：python3 -m pip install pandas pyarrow；或加 --quick") from None
    path = HERE / "outputs" / "omx_multicubes.parquet"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        print("正在下载关节表，约 4 MB ……")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)  # noqa: S310 固定的 https 地址
        tmp.rename(path)
    table = pd.read_parquet(path, columns=["action", "observation.state", "episode_index", "frame_index"])
    out = {}
    for ep in episodes:
        part = table[table.episode_index == ep]
        out[ep] = [
            (int(f), float(a[5]), float(s[5]))
            for f, a, s in zip(part.frame_index, part.action, part["observation.state"])
        ]
    return out


def find_grasps(rows: list[Row]) -> list[tuple[int, int, float, float]]:
    """返回每次抓取的（开始帧，结束帧，指令平均值，实际平均值）。"""
    grasps, start = [], None
    for i, (_, action, _) in enumerate(rows + [(0, 99.0, 99.0)]):
        if action < CLOSED and start is None:
            start = i
        elif action >= CLOSED and start is not None:
            if i - start > 10:
                hold = rows[start + 8 : i - 3]  # 去掉正在合上和正在松开的几帧
                mean = lambda k: sum(r[k] for r in hold) / len(hold)  # noqa: E731
                grasps.append((rows[start][0], rows[i - 1][0], mean(1), mean(2)))
            start = None
    return grasps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只用自带的一段数据，不联网")
    ap.add_argument("--episodes", type=int, nargs="+", default=[173, 174, 175])
    args = ap.parse_args()
    data = load_sample() if args.quick else load_full(args.episodes)
    for ep, rows in data.items():
        grasps = find_grasps(rows)
        print(f"\n第 {ep} 段：{len(rows)} 帧，{len(rows) / FPS:.1f} 秒，抓了 {len(grasps)} 次")
        print("  开始      松开      指令想合到   实际停在   差")
        for a, b, cmd, real in grasps:
            print(f"  {a / FPS:5.1f} 秒  {b / FPS:5.1f} 秒  {cmd:8.1f}  {real:9.1f}  {real - cmd:5.1f}")
    print("\n指令每次不同，实际总停在差不多的位置：方块挡住了夹爪。动作是目标，状态是结果。")


if __name__ == "__main__":
    main()
