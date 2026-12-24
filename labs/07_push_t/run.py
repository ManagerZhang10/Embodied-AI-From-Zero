"""推 T：同一张桌子，看人和三种模型各自怎么推。

python run.py human              看人推一遍，不用下载权重
python run.py direct             直接出动作（Diffusion Policy）
python run.py wam [--dream]      动作和画面一起学（UVA），--dream 把它预测的画面也画出来
python run.py world              世界模型（LeWorldModel），先在脑子里试，再动手
                                 默认做短题，加 --full 从头推到底

每次跑一局，动图存到 outputs/。加 --games 20 就连跑 20 局，只报成绩。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from push_t.env import GOAL, PushT

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FULL_STEPS, SHORT_STEPS, DONE = 300, 50, 0.95


def random_start(seed):
    """和 Diffusion Policy 官方评测同样的随机起点，测试种子从 100000 开始。"""
    r = np.random.RandomState(seed)
    return np.array([r.randint(50, 450), r.randint(50, 450), r.randint(100, 400), r.randint(100, 400), r.randn() * 2 * np.pi - np.pi])


def reached(state, goal):
    """短题的判断标准，和 LeWorldModel 官方评测一样：位置差不到 20，角度差不到 20 度。"""
    turn = abs(state[4] - goal[4]) % (2 * np.pi)
    return bool(np.linalg.norm(state[:4] - goal[:4]) < 20 and min(turn, 2 * np.pi - turn) < np.pi / 9)


def pick_device(name):
    import torch

    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def need(name, route):
    path = HERE / "weights" / name
    if not path.exists():
        sys.exit(f"还没下载权重，先跑：python -m push_t.get {route}")
    return path


# ---- 三种做法 ----


def play_full(think, look_back, seeds, say=True):
    """完整的推 T：看 look_back 帧，出 8 步，执行完再看。几局一起算，省时间。"""
    envs = [PushT(random_start(s)) for s in seeds]
    films = [[e.render(96)] * look_back for e in envs]
    spots = [[e.state[:2]] * look_back for e in envs]
    states = [[e.state] for e in envs]
    best, began, thinking, calls = [e.coverage() for e in envs], time.time(), 0.0, 0
    while live := [i for i in range(len(envs)) if best[i] < DONE and len(states[i]) <= FULL_STEPS]:
        t = time.time()
        moves = think(np.stack([films[i][-look_back:] for i in live]), np.stack([spots[i][-look_back:] for i in live]))
        thinking, calls = thinking + time.time() - t, calls + 1
        for i, targets in zip(live, moves):
            for target in targets:
                states[i].append(envs[i].step(target))
                films[i].append(envs[i].render(96))
                spots[i].append(envs[i].state[:2])
                best[i] = max(best[i], envs[i].coverage())
                if best[i] >= DONE or len(states[i]) > FULL_STEPS:
                    break
        if say and calls % 5 == 0:
            print(f"第 {calls} 次出动作，最高盖住 {np.mean(best):.0%}，{time.time() - began:.0f} 秒", flush=True)
    return states, best, thinking / calls


def run_direct(args):
    import torch

    from push_t.direct import DirectPolicy

    model = DirectPolicy.load(need("direct.safetensors", "direct"), args.device)
    dice = torch.Generator().manual_seed(0)
    return play_full(lambda film, spot: model.act(film, spot, rounds=args.rounds, generator=dice), 2, args.seeds)


def run_wam(args):
    import torch

    from push_t.wam import VideoActionModel

    need("wam.ckpt", "wam")
    model, dreams = VideoActionModel(args.device), []
    torch.manual_seed(0)

    def think(film, spot):
        if not args.dream:
            return model.act(film)
        moves, dream = model.act_and_dream(film)
        dreams.append(dream[0])
        return moves[:, :8]

    states, best, cost = play_full(think, 16, args.seeds)
    args.dreams = dreams
    return states, best, cost


def run_world(args):
    import torch

    from push_t.world_model import WorldModel, to_moves

    model = WorldModel.load(need("world.pt", "world"), args.device)
    dice = torch.Generator().manual_seed(42)
    tasks, all_states, won, cost = json.loads((HERE / "tasks.json").read_text()), [], [], []
    if args.full:      # 目标画面：T 正好在绿色位置，圆点停在人推完时停的地方
        hand = json.loads((HERE / "human.json").read_text())["last_frame"][:2]
        jobs, limit = [(s, random_start(s), [*hand, *GOAL]) for s in args.seeds], FULL_STEPS
    else:
        jobs, limit = [(n, tasks[n]["start"], tasks[n]["goal"]) for n in args.tasks], SHORT_STEPS
    for n, begin, end in jobs:
        env, goal = PushT(begin), PushT(end)
        wanted, states, best = model.see([goal.render(224)])[0], [env.state], env.coverage()

        def finished():
            return best >= DONE if args.full else reached(env.state, goal.state)

        while len(states) <= limit and not finished():
            t = time.time()
            plan = to_moves(model.plan(model.see([env.render(224)])[0], wanted, generator=dice))
            cost.append(time.time() - t)
            for move in plan:
                states.append(env.step(env.state[:2] + move))
                best = max(best, env.coverage())
                if finished():
                    break
        all_states.append(states)
        won.append(best if args.full else finished())
        print(f"第 {n} 题  {'做成' if finished() else '没做成'}  用了 {len(states) - 1} 步" + (f"，最高盖住 {best:.0%}" if args.full else ""), flush=True)
    if not args.full:
        args.goal = goal.state
    return all_states, won, float(np.mean(cost))


# ---- 存动图 ----


def save_gif(path, states, goal=None, dreams=None, size=256):
    from PIL import Image

    frames, ghost = [], PushT(goal).render(size) if goal is not None else None
    for k, s in enumerate(states):
        image = PushT(s).render(size)
        if ghost is not None:          # 短题的目标不在绿色位置，用淡影标出来
            image = np.where(ghost.min(-1, keepdims=True) < 250, (image * 0.6 + ghost * 0.4).astype(np.uint8), image)
        if dreams:                     # 左边真实画面，右边是模型事先预测的同一时刻
            chunk = min(max(k - 1, 0) // 8, len(dreams) - 1)
            image = np.hstack([image, dreams[chunk][min((max(k - 1, 0) % 8) // 4, 1)]])
        frames.append(Image.fromarray(image))
    path.parent.mkdir(exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:] + [frames[-1]] * 15, duration=100, loop=0)
    print(f"动图  {path}")


def human():
    demo = json.loads((HERE / "human.json").read_text())
    env = PushT(demo["start"])
    states = [env.state] + [env.step(a) for a in demo["actions"]]
    off = np.linalg.norm(states[-2][2:4] - np.array(demo["last_frame"][2:4]))
    print(f"人推了 {len(demo['actions'])} 步，盖住目标 {env.coverage():.0%}。重放到录像最后一帧，T 的位置差 {off:.2f}，桌面宽 512")
    return states


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("route", choices=["human", "direct", "wam", "world"])
    p.add_argument("--seed", type=int, default=100000, help="direct 和 wam 从哪个随机起点开始")
    p.add_argument("--task", type=int, default=0, help="world 做第几道短题，0 到 49")
    p.add_argument("--full", action="store_true", help="world 不做短题，从随机起点推到绿色目标")
    p.add_argument("--games", type=int, default=1, help="连跑几局")
    p.add_argument("--rounds", type=int, default=100, help="direct 去噪走几步")
    p.add_argument("--dream", action="store_true", help="wam 同时画出未来画面")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    if args.route == "human":
        return save_gif(OUT / "human.gif", human())
    args.device = pick_device(args.device)
    args.seeds = list(range(args.seed, args.seed + args.games))
    args.tasks = list(range(args.task, min(args.task + args.games, 50)))
    if args.full and args.route != "world":
        sys.exit("--full 只给 world 用，另外两种本来就是从头推到底")
    if args.dream and args.games > 1:
        sys.exit("--dream 一次只跑一局")

    states, result, cost = {"direct": run_direct, "wam": run_wam, "world": run_world}[args.route](args)
    short = args.route == "world" and not args.full
    if short:
        print(f"\n做成 {sum(result)} / {len(result)}，想一次 {cost:.1f} 秒")
    else:
        print(f"\n做成 {sum(b >= DONE for b in result)} / {len(result)}，平均最高盖住 {np.mean(result):.0%}，出一次动作 {cost:.1f} 秒")
    name = f"{args.route}_full" if args.full else args.route
    if args.games > 1:
        ids = args.tasks if short else args.seeds
        rows = [{"id": i, "result": round(float(r), 3), "steps": len(s) - 1} for i, r, s in zip(ids, result, states)]
        OUT.mkdir(exist_ok=True)
        (OUT / f"{name}_{args.games}games.json").write_text("[\n" + ",\n".join(map(json.dumps, rows)) + "\n]\n")
        print(f"每局的结果  {OUT / f'{name}_{args.games}games.json'}")
    else:
        save_gif(OUT / f"{name}_{args.task if short else args.seed}.gif", states[0], getattr(args, "goal", None), getattr(args, "dreams", None))


if __name__ == "__main__":
    main()
