"""下载三个模型的公开权重，存到 weights/。断了重跑同一条命令，会接着下。

用法：python -m push_t.get [direct] [world] [wam]，不写就全下。
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "weights"
HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

DIRECT = (
    f"{HF}/lerobot/diffusion_pusht/resolve/046fc281b07dcb97b191aaf3d48b457347f3dabe/model.safetensors",
    "direct.safetensors",
    "42bddc7d0fe1ef928d708c207a2c9bb8ab7166c2d2b28d3c6abb955e18fb7594",
)
WORLD = (
    f"{HF}/quentinll/lewm-pusht/resolve/22b330c28c27ead4bfd1888615af1340e3fe9052/weights.pt",
    "world.pt",
    "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607",
)
# UVA 的权重只放在作者的 Google Drive 上
WAM_DRIVE, WAM_FILE = "1OduHcxfc2hqUYSccMQNf9g-vAt-q2UhF", "wam.ckpt"
WAM_SHA = "114dd771f946311fc72208439937009ad8a8f027a1e843ec42625d1cfe38bcbc"
# UVA 的网络代码从官方仓库的固定版本取，只取推理用得到的 16 个文件
UVA_COMMIT = "fe3dec81af565fbb2d686072722f12340be31293"
UVA_FILES = """common/pytorch_util.py
model/autoregressive/diffusion/__init__.py
model/autoregressive/diffusion/diffusion_utils.py
model/autoregressive/diffusion/gaussian_diffusion.py
model/autoregressive/diffusion/respace.py
model/autoregressive/diffusion_action_loss.py
model/autoregressive/diffusion_loss.py
model/autoregressive/mar_con_unified.py
model/common/dict_of_tensor_mixin.py
model/common/module_attr_mixin.py
model/common/normalizer.py
policy/base_image_policy.py
policy/unified_video_action_policy.py
utils/data_utils.py
utils/language_model.py
vae/vaekl.py""".split()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def fetch(url, path, sha=None, tries=5):
    """网络卡住或断开就重试，已经下好的部分不重下。"""
    for i in range(tries):
        try:
            return _fetch(url, path, sha)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise
            error = e
        except OSError as e:
            error = e
        print(f"断了，重试  {Path(path).name}  {error}", flush=True)
        time.sleep(2 * i + 1)
    sys.exit(f"{Path(path).name} 下不下来：{error}")


def _fetch(url, path, sha):
    path = Path(path)
    if path.exists():
        print(f"已有  {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "push-t-lab", **({"Range": f"bytes={done}-"} if done else {})})
    with urllib.request.urlopen(request, timeout=15) as r:
        if done and r.status != 206:      # 站点不支持续传，就从头来
            done = 0
        total = done + int(r.headers.get("Content-Length") or 0)
        shown = time.time()
        with open(part, "ab" if done else "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
                done += len(block)
                if time.time() - shown > 10:
                    shown = time.time()
                    print(f"下载中  {path.name}  {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
    finish(part, path, sha)


def finish(part, path, sha):
    if sha and sha256(part) != sha:
        part.unlink()
        sys.exit(f"{path.name} 和预期的文件不一样，已删掉。重跑一次；还不行就是上游换了文件。")
    part.rename(path)
    print(f"完成  {path.name}  {path.stat().st_size / 1e6:.0f} MB")


def get_wam():
    base = f"https://raw.githubusercontent.com/ShuangLI59/unified_video_action/{UVA_COMMIT}/unified_video_action"
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name: fetch(f"{base}/{name}", ROOT / "uva/unified_video_action" / name), UVA_FILES))
    path = ROOT / WAM_FILE
    if path.exists():
        print(f"已有  {path.name}")
        return
    import gdown

    part = path.with_name(path.name + ".part")
    gdown.download(id=WAM_DRIVE, output=str(part), resume=part.exists())
    if not part.exists():
        sys.exit("Google Drive 没下下来。换个网络，或过一会儿再试。")
    finish(part, path, WAM_SHA)


def main():
    want = sys.argv[1:] or ["direct", "world", "wam"]
    if "direct" in want:
        fetch(DIRECT[0], ROOT / DIRECT[1], DIRECT[2])
    if "world" in want:
        fetch(WORLD[0], ROOT / WORLD[1], WORLD[2])
    if "wam" in want:
        get_wam()


if __name__ == "__main__":
    main()
