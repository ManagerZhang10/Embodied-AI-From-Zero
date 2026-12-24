"""世界模型走远路：只给终点画面，和沿途给几张中间画面，差多少。

用 10 段人工示范的起点和终点。中间画面取自示范，每 25 步一张。
两种给法的步数上限一样，都是示范长度的 2 倍。

python guide.py            先做 1 段，约 1 分钟
python guide.py --games 10 做完 10 段
"""

import argparse
import json

import torch

from push_t.env import PushT
from push_t.world_model import WorldModel, to_moves
from run import HERE, need, pick_device, reached


def travel(model, start, waypoints, limit):
    """依次去够每一张画面。每张最多想两次，够不到就换下一张。"""
    dice, env, steps = torch.Generator().manual_seed(42), PushT(start), 0
    goals = [PushT(w) for w in waypoints]
    wanted = model.see([g.render(224) for g in goals])
    at, tries = 0, 0
    while steps < limit:
        plan = to_moves(model.plan(model.see([env.render(224)])[0], wanted[at], generator=dice))
        for move in plan:
            env.step(env.state[:2] + move)
            steps += 1
            if reached(env.state, goals[at].state):
                break
        tries += 1
        here, last = reached(env.state, goals[at].state), at == len(goals) - 1
        if here and last:
            return True
        if (here or tries == 2) and not last:
            at, tries = at + 1, 0
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--skip", type=int, default=5, help="从第几段开始")
    args = p.parse_args()
    if args.games > 1:
        args.skip = 0
    model = WorldModel.load(need("world.pt", "world"), pick_device("auto"))
    trips, score = json.loads((HERE / "waypoints.json").read_text())[args.skip :][: args.games], [0, 0]
    word = {True: "到了", False: "没到"}
    for t in trips:
        limit = 2 * t["steps"]
        only_end = travel(model, t["start"], t["waypoints"][-1:], limit)
        guided = travel(model, t["start"], t["waypoints"], limit)
        score = [score[0] + only_end, score[1] + guided]
        print(f"第 {t['episode']} 段示范，{t['steps']} 步　只给终点：{word[only_end]}　给 {len(t['waypoints'])} 张画面：{word[guided]}", flush=True)
    print(f"\n到达终点　只给终点 {score[0]} / {len(trips)}　沿途给画面 {score[1]} / {len(trips)}")


if __name__ == "__main__":
    main()
