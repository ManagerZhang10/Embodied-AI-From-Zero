"""第 0 步：开始前看看这台电脑够不够用。"""

import platform
import shutil
import subprocess
import sys

from starter.paths import ROOT

NEED_DISK, NEED_MEM = 20, 16


def memory_gb():
    if sys.platform == "darwin":
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30
    if sys.platform.startswith("linux"):
        kb = next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemTotal"))
        return kb / 2**20
    return 0


def main():
    import torch

    ok = True

    def line(name, good, text, hint=""):
        nonlocal ok
        ok &= good
        print(f"{'✓' if good else '✗'} {name}：{text}{'' if good else '  → ' + hint}")

    line("Python", sys.version_info[:2] == (3, 12), platform.python_version(), "请用 3.12，按 README 重建环境")
    mem = memory_gb()
    line("内存", mem >= NEED_MEM - 0.5, f"{mem:.0f} GB", f"至少 {NEED_MEM} GB")
    disk = shutil.disk_usage(ROOT).free / 1e9
    line("磁盘剩余", disk >= NEED_DISK, f"{disk:.0f} GB", f"至少留 {NEED_DISK} GB")
    if torch.backends.mps.is_available():
        dev = "Apple 芯片显卡（MPS）"
    elif torch.cuda.is_available():
        dev = f"NVIDIA {torch.cuda.get_device_name()}（代码支持，作者没有实测）"
    else:
        dev = ""
    line("加速设备", bool(dev), dev or "没有找到", "只有 CPU 会非常慢，不建议继续")
    try:
        import lerobot

        line("LeRobot", True, lerobot.__version__)
    except ImportError:
        line("LeRobot", False, "没装上", "重新执行安装命令")
    print("可以开始" if ok else "先解决打 ✗ 的项目")
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
