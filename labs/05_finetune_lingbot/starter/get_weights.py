"""第 2 步：只下载用得到的权重，边下边转精度。

官方权重是 25.5 GB 的 fp32。这里按张量做分段下载：
- 冻结不动的部分（视觉语言骨干、32 个路由专家）转成 bf16，体积减半；
- 动作专家里可能要训练的部分保留 fp32；
- 词表只取这条任务指令用到的几十行；
- 蒸馏用的教师头用不到，不下。
落盘约 12.5 GB。中断后重跑会接着下。
"""

import argparse
import json
import math
import struct
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, SimpleQueue

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from starter.paths import SHARDS, SOURCE, SOURCES, WEIGHTS

VLM = "model.qwenvl_with_expert.qwenvl.model."
EXPERT = "model.qwenvl_with_expert.qwen_expert.model."
HEADS = ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out")
QUERIES = ("depth_align_embs", "current_video_align_embs", "future_depth_align_embs", "future_video_align_embs",
           "current_shared_task_proj", "future_shared_task_proj")
N_LAYERS = 36


RECEIVED = [0]  # 已经收到的字节，只用来显示进度


def fetch(url, start, end, tries=8):
    """下载 [start, end) 字节，断线重试。"""
    buf = bytearray()
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start + len(buf)}-{end - 1}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise OSError(f"服务器没有按分段返回，状态码 {r.status}")
                while chunk := r.read(1 << 20):
                    buf += chunk
                    RECEIVED[0] += len(chunk)
            if len(buf) == end - start:
                return buf
        except OSError as e:
            if attempt == tries - 1:
                raise
            print(f"  重试 {attempt + 1}：{e}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise OSError(f"下载不完整：{url} {start}-{end}")


def load_index(source):
    path = WEIGHTS / f"index_{source}.json"
    if path.exists():
        return json.loads(path.read_text())

    def head(i):
        url = SOURCES[source].format(i=i)
        n = struct.unpack("<Q", fetch(url, 0, 8))[0]
        h = json.loads(fetch(url, 8, 8 + n))
        h.pop("__metadata__", None)
        return {k: {"shape": v["shape"], "url": url, "start": 8 + n + v["data_offsets"][0],
                    "end": 8 + n + v["data_offsets"][1]} for k, v in h.items()}

    index = {}
    with ThreadPoolExecutor(3) as ex:
        for part in ex.map(head, range(1, SHARDS + 1)):
            index.update(part)
    WEIGHTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(index))
    return index


def get_tensor(meta, dtype):
    raw = fetch(meta["url"], meta["start"], meta["end"])
    t = torch.from_numpy(np.frombuffer(raw, dtype=np.float32)).reshape(meta["shape"])
    return t.to(dtype).clone()


def plan(index):
    """文件名 -> {张量名: 精度}。动作专家排最前，骨干按层排后面。"""
    files = {"heads": {k: torch.float32 for k in index if k.split(".")[1] in HEADS}}
    for i in range(N_LAYERS):
        p = f"{EXPERT}layers.{i}."
        files[f"expert_{i:02d}"] = {k: torch.bfloat16 if ".experts." in k else torch.float32
                                    for k in index if k.startswith(p)}
    files["heads"][EXPERT + "norm.weight"] = torch.float32
    # 骨干里一维的归一化参数很小，保留 fp32，矩阵才转 bf16
    half = lambda k: torch.float32 if len(index[k]["shape"]) == 1 else torch.bfloat16  # noqa: E731
    files["queries"] = {k: torch.float32 for k in index if k.split(".")[1] in QUERIES}
    files["vision"] = {k: half(k) for k in index if k.startswith(VLM + "visual.")}
    for i in range(N_LAYERS):
        p = f"{VLM}language_model.layers.{i}."
        files[f"backbone_{i:02d}"] = {k: half(k) for k in index if k.startswith(p)}
    return files


def get_embedding_rows(index, token_ids):
    """词表有 15 万行，只取用到的行。"""
    meta = index[VLM + "language_model.embed_tokens.weight"]
    width = meta["shape"][1] * 4
    ids = sorted(set(token_ids))
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(lambda i: fetch(meta["url"], meta["start"] + i * width, meta["start"] + (i + 1) * width), ids))
    table = torch.from_numpy(np.frombuffer(b"".join(rows), dtype=np.float32).copy()).reshape(len(ids), -1)
    save_file({"ids": torch.tensor(ids), "rows": table}, WEIGHTS / "embedding_rows.safetensors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=[*SOURCES, "both"], default=SOURCE,
                    help="both：两个站点同时下，能把带宽用满")
    ap.add_argument("--only", choices=["action", "backbone", "all"], default="all")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    names = list(SOURCES) if args.source == "both" else [args.source]
    indexes = [load_index(n) for n in names]
    index = indexes[0]
    files = plan(index)
    if args.only == "action":
        files = {k: v for k, v in files.items() if k == "heads" or k.startswith("expert")}
    elif args.only == "backbone":
        files = {k: v for k, v in files.items() if not (k == "heads" or k.startswith("expert"))}
    if args.only != "action" and not (WEIGHTS / "embedding_rows.safetensors").exists():
        from starter.model import prompt_token_ids

        get_embedding_rows(index, prompt_token_ids())

    size = lambda name: sum(index[k]["end"] - index[k]["start"] for k in files[name])
    todo = [n for n in files if not (WEIGHTS / f"{n}.safetensors").exists()]
    total = sum(map(size, todo))
    print(f"来源 {args.source}，待下载 {len(todo)} 个文件，网络流量约 {total / 1e9:.1f} GB", flush=True)
    done, t0, before = 0, time.time(), RECEIVED[0]

    def progress(what):
        got = (RECEIVED[0] - before) / 1e9
        print(f"{what:12s}  已收 {got:5.2f}/{total / 1e9:.1f} GB  {got * 1e3 / (time.time() - t0):.1f} MB/s", flush=True)

    def job(name, src):
        out = WEIGHTS / f"{name}.safetensors"
        tensors = {k: get_tensor(src[k], dt) for k, dt in files[name].items()}
        tmp = out.with_suffix(".part")
        save_file(tensors, tmp)
        tmp.rename(out)

    # 每个站点一组线程，各自从同一个待办列表里领活，快的站点自然多干
    queue, results = SimpleQueue(), SimpleQueue()
    for n in todo:
        queue.put(n)

    def worker(src):
        while True:
            try:
                name = queue.get_nowait()
            except Empty:
                return
            try:
                results.put((name, job(name, src)))
            except Exception as e:  # noqa: BLE001 交给主线程报错
                results.put((name, e))
                return

    with ThreadPoolExecutor(args.workers * len(indexes)) as ex:
        for src in indexes:
            for _ in range(args.workers):
                ex.submit(worker, src)
        while done < len(todo):
            try:
                n, got = results.get(timeout=15)
            except Empty:
                progress("下载中")
                continue
            if isinstance(got, Exception):
                raise SystemExit(f"{n} 下载失败：{got}\n重跑同一条命令会接着下")
            done += 1
            progress(f"{n} 完成")

    params = 0
    for n in files:
        for k, v in load_file(WEIGHTS / f"{n}.safetensors").items():
            assert list(v.shape) == index[k]["shape"], k
            params += math.prod(v.shape)
    disk = sum(p.stat().st_size for p in WEIGHTS.glob("*.safetensors"))
    print(f"核对完成：{params / 1e9:.3f} B 参数，落盘 {disk / 1e9:.1f} GB")


if __name__ == "__main__":
    sys.exit(main())
