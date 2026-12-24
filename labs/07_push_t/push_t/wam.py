"""UVA：同一份权重，可以只出动作，也可以连未来画面一起出。

网络代码用官方仓库 https://github.com/ShuangLI59/unified_video_action（MIT），由 get.py 下载。
这里只负责把它装起来，并改两处让它能在 Mac 上跑。
"""

from __future__ import annotations

import collections
import contextlib
import io
import pickle
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

from .get import ROOT, WAM_FILE

LOOK_BACK, EXECUTE = 16, 8
AT_ONCE = 4                  # 一次最多算几局，再多内存吃不消
FRAMES = (3, 7, 11, 15)      # 看过去 16 帧里的这 4 帧，也预测未来 16 步里的这 4 帧

# 权重文件里只该有这些普通类型，多出别的就拒绝加载，避免执行来路不明的代码
ALLOWED = {
    ("builtins", "dict"), ("builtins", "list"), ("builtins", "int"),
    ("__builtin__", "dict"), ("__builtin__", "list"), ("__builtin__", "long"),
    ("_codecs", "encode"), ("collections", "OrderedDict"), ("collections", "defaultdict"),
    ("omegaconf.base", "ContainerMetadata"), ("omegaconf.base", "Metadata"),
    ("omegaconf.dictconfig", "DictConfig"), ("omegaconf.listconfig", "ListConfig"), ("omegaconf.nodes", "AnyNode"),
    ("torch", "FloatStorage"), ("torch._utils", "_rebuild_tensor_v2"), ("typing", "Any"),
}


class Careful(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"权重文件里有不该出现的类型：{module}.{name}")
        return super().find_class(module, name)


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _import_official(device):
    folder = str(ROOT / "uva")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    # 推 T 没有语言指令，用不到语言模型，换成空的，少装一个大依赖
    no_language = types.ModuleType("unified_video_action.utils.language_model")
    no_language.get_text_model = lambda *a: (None, None, 0)
    no_language.extract_text_features = None
    sys.modules[no_language.__name__] = no_language
    if "zarr" not in sys.modules:      # 只在类型标注里出现
        sys.modules["zarr"] = types.SimpleNamespace(Array=type("Array", (), {}))

    from unified_video_action.model.autoregressive.diffusion import gaussian_diffusion
    from unified_video_action.policy.unified_video_action_policy import UnifiedVideoActionPolicy

    def single_precision(values, t, shape):
        out = torch.as_tensor(np.asarray(values, dtype=np.float32), device=t.device)[t]
        return out.view(-1, *[1] * (len(shape) - 1)).expand(shape)

    gaussian_diffusion._extract_into_tensor = single_precision      # Mac 的 GPU 不支持双精度
    torch.Tensor.cuda = lambda self, *a, **k: self.to(device)       # 官方代码写死了 .cuda()
    return UnifiedVideoActionPolicy


class VideoActionModel:
    def __init__(self, device):
        from omegaconf import OmegaConf

        Policy = _import_official(device)
        careful = types.SimpleNamespace(Unpickler=Careful, __name__="careful", load=lambda f, **k: Careful(f, **k).load())
        saved = torch.load(ROOT / WAM_FILE, map_location="cpu", weights_only=False, mmap=True, pickle_module=careful)
        config = OmegaConf.create(OmegaConf.to_container(saved["cfg"].model.policy, resolve=False))
        shapes = OmegaConf.create(OmegaConf.to_container(saved["cfg"].task.shape_meta))
        for key in ("_target_", "shape_meta"):
            config.pop(key, None)
        config.autoregressive_model_params.pretrained_model_path = None
        config.vae_model_params.autoencoder_path = None
        with _quiet():
            self.net = Policy(shape_meta=shapes, task_name="pusht", normalizer_type="all", **config)
        missing = self.net.load_state_dict(saved["state_dicts"]["ema_model"], strict=False)
        assert not missing.missing_keys and not missing.unexpected_keys, missing
        self.net.eval().requires_grad_(False).to(device)
        self.device = device

    def _look(self, images):
        """最近 16 帧 96×96 画面（局, 16, 96, 96, 3）→ 压缩后的 4 帧。"""
        x = torch.from_numpy(np.asarray(images)[:, list(FRAMES)]).permute(0, 1, 4, 2, 3).float().to(self.device)
        n = len(x)
        x = F.interpolate((x / 255).flatten(0, 1), size=(256, 256), mode="bilinear", align_corners=False) * 2 - 1
        z = self.net.vae_model.encode(x).sample().mul_(0.2325)
        return z.view(n, 4, *z.shape[1:])

    def _run(self, images, mode):
        parts = [self._run_few(images[i : i + AT_ONCE], mode) for i in range(0, len(images), AT_ONCE)]
        z = None if mode == "policy_model" else torch.cat([z for z, _ in parts])      # 只出动作时没有画面
        return z, np.concatenate([a for _, a in parts])

    def _run_few(self, images, mode):
        with _quiet(), torch.inference_mode():
            z, a = self.net.model.sample_tokens(
                bsz=len(images), cond=self._look(images), num_iter=1, cfg=1, temperature=0.95, task_mode=mode, vae_model=self.net.vae_model
            )
            a = self.net.normalizer["action"].unnormalize(a[..., :2]).cpu().numpy()
        if self.device == "mps":
            torch.mps.empty_cache()
        return z, a

    def act(self, images):
        """只出动作：未来 16 步，返回前 8 步。"""
        return self._run(images, "policy_model")[1][:, :EXECUTE]

    def act_and_dream(self, images):
        """动作和未来画面一起出。返回 16 步动作，和第 4、8、12、16 步的预测画面。"""
        z, a = self._run(images, "video_model")
        with torch.inference_mode():
            x = self.net.vae_model.decode(z / 0.2325)
        x = ((x.clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
        return a, x.reshape(len(images), 4, *x.shape[1:])
