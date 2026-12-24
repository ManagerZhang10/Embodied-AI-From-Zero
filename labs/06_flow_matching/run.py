#!/usr/bin/env python3
"""绕障碍物：直接回归会撞上去，流匹配会选一边。

示范里一半人从左边绕，一半人从右边绕。每条示范是 8 步横向位置。
只用标准库。流匹配这里不训练网络，直接用示范算出「训练到完美时，网络会输出什么」。
"""

from __future__ import annotations

import argparse
import math
import random

STEPS = 8          # 一段动作有几步
OBSTACLE = 0.5     # 障碍物占据中间 -0.5 到 0.5


def make_demos(rng: random.Random, n: int) -> list[list[float]]:
    demos = []
    for i in range(n):
        side = -1 if i % 2 == 0 else 1
        width = side * rng.gauss(1.0, 0.08)
        demos.append([width * math.sin(math.pi * k / (STEPS - 1)) for k in range(STEPS)])
    return demos


def regress(demos: list[list[float]]) -> list[float]:
    """均方误差的最优解就是所有示范的平均。"""
    return [sum(d[k] for d in demos) / len(demos) for k in range(STEPS)]


def ideal_velocity(x: list[float], t: float, demos: list[list[float]]) -> list[float]:
    """训练目标是 噪声 - 动作。给定 x_t，完美网络输出它的平均值。"""
    logits = [-sum((x[k] - (1 - t) * d[k]) ** 2 for k in range(STEPS)) / (2 * t * t) for d in demos]
    top = max(logits)
    weights = [math.exp(v - top) for v in logits]
    total = sum(weights)
    return [
        sum(w * (x[k] - d[k]) for w, d in zip(weights, demos)) / (total * t)
        for k in range(STEPS)
    ]


def generate(rng: random.Random, demos: list[list[float]], n_steps: int) -> list[float]:
    """从纯噪声（t=1）走到动作（t=0）。"""
    x = [rng.gauss(0, 1) for _ in range(STEPS)]
    for i in range(n_steps):
        t = 1 - i / n_steps
        v = ideal_velocity(x, t, demos)
        x = [x[k] - v[k] / n_steps for k in range(STEPS)]
    return x


def outcome(path: list[float]) -> str:
    middle = path[STEPS // 2]
    if abs(middle) < OBSTACLE:
        return "撞上"
    return "左绕" if middle < 0 else "右绕"


def draw(path: list[float]) -> str:
    rows = []
    for k, value in enumerate(path):
        cells = [" "] * 31
        if k in (STEPS // 2 - 1, STEPS // 2):
            for c in range(31):
                if abs((c - 15) / 10) < OBSTACLE:
                    cells[c] = "#"
        cells[max(0, min(30, round(value * 10) + 15))] = "o"
        rows.append("  |" + "".join(cells) + "|")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="少生成一些，几乎瞬间跑完")
    parser.add_argument("--steps", type=int, default=10, help="从噪声走到动作分几小步")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    demos = make_demos(rng, 60 if args.quick else 200)
    n = 100 if args.quick else 1000

    average = regress(demos)
    print("直接回归：学到的是所有示范的平均")
    print(draw(average))
    print(f"  结果：{outcome(average)}\n")

    sample = generate(rng, demos, args.steps)
    print(f"流匹配：从噪声走 {args.steps} 小步，生成一段动作")
    print(draw(sample))
    print(f"  结果：{outcome(sample)}\n")

    print(f"各生成 {n} 段，数一数：")
    for n_steps in sorted({1, 2, 4, args.steps}):
        counts = {"左绕": 0, "右绕": 0, "撞上": 0}
        for _ in range(n):
            counts[outcome(generate(rng, demos, n_steps))] += 1
        print(f"  走 {n_steps:>2} 小步  " + "  ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
