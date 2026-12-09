# vf_loader.py
# -*- coding: utf-8 -*-

from __future__ import annotations
from typing import Any, Dict, Tuple, Optional
import os
import torch


def _unwrap_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    """
    兼容各种保存格式：
    - 直接 state_dict (key->tensor)
    - {"state_dict": ...}
    - {"model": ...}
    - {"net": ...}
    - {"module": ...}
    """
    if isinstance(ckpt, dict):
        for k in ["state_dict", "model", "net", "module"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
        # 也可能本身就是 state_dict
        # 但要过滤掉明显不是参数的字段（如 'meta' / 'args'）
        tensor_like = {k: v for k, v in ckpt.items() if torch.is_tensor(v)}
        if len(tensor_like) > 0:
            return tensor_like
    raise ValueError(f"Unrecognized checkpoint format: type={type(ckpt)} keys={list(ckpt.keys())[:20] if isinstance(ckpt, dict) else None}")


def load_frozen_vf(
    ckpt_path: str,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    *,
    # 如果 ckpt 里没有记录超参，就用这些默认值（与你 trainVF.py 默认一致）
    D: int = 101,
    H: int = 2048,
    B_blocks: int = 6,
    n_layers: int = 28,  # 24  36
    c_dim: int = 2304,
    strict: bool = True,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """
    加载 VFNet，并冻结参数（eval + requires_grad=False）。
    返回: (vf_net, meta)
      - meta 会尽量返回 ckpt 里带的额外信息（比如 args / step 等），没有就空 dict
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"VF checkpoint not found: {ckpt_path}")

    # 你 trainVF 保存的 ckpt 可能在 CPU/任意设备上，先 map 到 cpu 最稳
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # ---- 构建网络（跟 VFNet 训练脚本一致）----
    from VF_Network import build_vf

    # ---- 取 state_dict 并 load ----
    sd = _unwrap_state_dict(ckpt)

    # 兼容 DataParallel/DeepSpeed 保存时带 "module." 前缀
    if any(k.startswith("module.") for k in sd.keys()):
        sd = {k[len("module."):]: v for k, v in sd.items()}

    saved = ckpt.get("args", {})
    dims = dict(D=D, H=H, B_blocks=B_blocks, n_layers=n_layers, c_dim=c_dim)
    for key in dims:
        if key in saved:
            dims[key] = saved[key]
    # Older MLP checkpoints saved zero when the layer count came from the data.
    if dims["n_layers"] == 0:
        dims["n_layers"] = sd["layer_embed.weight"].shape[0]
    vf_net = build_vf(vf_arch=saved.get("vf_arch", "mlp"),
                      n_heads=saved.get("n_heads", 4), **dims)

    missing, unexpected = vf_net.load_state_dict(sd, strict=strict)
    if (missing or unexpected) and strict:
        raise RuntimeError(
            f"load_state_dict strict=True failed.\nmissing={missing}\nunexpected={unexpected}\n"
            f"Tip: set strict=False or check D/H/B_blocks/n_layers/c_dim match your trained VFNet."
        )

    # ---- 冻结 + 移动设备/精度 ----
    vf_net.eval()
    for p in vf_net.parameters():
        p.requires_grad_(False)

    vf_net = vf_net.to(device=device, dtype=dtype)

    # ---- meta 信息（可选）----
    meta: Dict[str, Any] = {}
    if isinstance(ckpt, dict):
        for k in ["args", "config", "step", "epoch", "meta"]:
            if k in ckpt and not torch.is_tensor(ckpt[k]):
                meta[k] = ckpt[k]

    # 把不严格加载的信息也放进去，方便你 debug
    if not strict:
        meta["missing_keys"] = missing
        meta["unexpected_keys"] = unexpected

    return vf_net, meta
