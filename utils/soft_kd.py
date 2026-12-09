# """Soft KD (top-k + 'others' bucket) for autoregressive LMs.
#
# Expected jsonl format per line:
# {
#   "prompt": "...",
#   "rollout": [
#     {
#       "step": 0,
#       "topk": {
#         "token_ids": [...K...],
#         "logits": [...K...],
#         "others_logit": float,
#         "bucket_logits": [...K+1...]   # optional; if absent, we will build it
#       },
#       "chosen": {"token_id": int, ...}
#     },
#     ...
#   ]
# }
#
# This module provides:
# - load_jsonl_prompt_rollout
# - build_softkd_example
# - build_softkd_train_val_from_stage_jsonl
# - SoftKDCollator
# - SoftKDTrainer
#
# You can plug these into your existing training script.
# """
#
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

try:
    from transformers import Trainer
except Exception:  # pragma: no cover
    Trainer = object  # type: ignore


def load_jsonl_prompt_rollout(path: str, limit: int = -1) -> List[Dict[str, Any]]:
    """Load jsonl where each line contains at least `prompt` and `rollout`."""
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit > 0 and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items
def center_logits(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(dim=-1, keepdim=True)

def _extract_rollout_teacher_info(
    ex: Dict[str, Any],
    rollout_key: str = "rollout",
    topk_key: str = "topk",
    chosen_key: str = "gold",
) -> Tuple[List[int], List[List[int]], List[List[float]]]:
    """Return (chosen_ids, topk_ids_per_step, bucket_logits_per_step)."""
    rollout = ex[rollout_key]
    chosen_ids: List[int] = []
    topk_ids: List[List[int]] = []
    bucket_logits: List[List[float]] = []

    for step_info in rollout:
        chosen_ids.append(int(step_info[chosen_key]["token_id"]))
        tk = step_info[topk_key]
        tk_ids = [int(x) for x in tk["token_ids"]]
        topk_ids.append(tk_ids)

        if "bucket_logits" in tk and tk["bucket_logits"] is not None:
            bl = [float(x) for x in tk["bucket_logits"]]
        else:
            # Build [topk_logits..., others_logit]
            bl = [float(x) for x in tk["logits"]] + [float(tk["others_logit"])]
        bucket_logits.append(bl)

    return chosen_ids, topk_ids, bucket_logits

def vf_predict_next_layer_logits(
     vf_net: torch.nn.Module,
     x_layer: torch.Tensor,     # [N, D]
     layer_id: torch.Tensor,    # [N] long
     history_c: torch.Tensor,   # [N, c_dim]
     layer_emb: torch.Tensor,   # [N, emb_dim]
     n_layers: int,
     n_euler: int = 1,
     eps_t: float = 1e-5,
 ) -> torch.Tensor:
     """用 VFNet 从 layer_id 的 time 积分到下一层 time，预测 x_{layer+1}。"""
     device = x_layer.device
     model_dtype = next(vf_net.parameters()).dtype
     x = x_layer.to(dtype=model_dtype)
     c = history_c.to(dtype=model_dtype)
     e = layer_emb.to(dtype=model_dtype)
     lid = layer_id.to(device=device, dtype=torch.long)
     t0 = (lid.float() / float(n_layers)).clamp(0.0, 1.0 - eps_t)  # [N]
     t1 = ((lid.float() + 1.0) / float(n_layers)).clamp(0.0, 1.0 - eps_t)
     dt = ((t1 - t0) / float(max(1, n_euler))).to(torch.float32)   # [N]
     t = t0.to(torch.float32)
     for _ in range(max(1, n_euler)):
         t_in = t.to(dtype=model_dtype)
         v = vf_net(x, t_in, lid, c, e)  # [N,D]
         x = x + dt.to(dtype=model_dtype)[:, None] * v
         t = (t + dt).clamp(0.0, 1.0 - eps_t)
     return x  # [N,D]
def build_softkd_example(
    ex: Dict[str, Any],
    tokenizer,
    max_len: int,
    prefix: str = "",
    suffix: str = "",
    prompt_key: str = "prompt",
    rollout_key: str = "rollout",
) -> Dict[str, Any]:
    """Create one training sample:

    - input is (prefix + prompt + suffix)
    - labels are only the rollout chosen tokens (teacher-chosen sequence)
    - teacher_topk_ids / teacher_bucket_logits are aligned per generated step

    Note: we assume teacher and student share the same tokenizer / vocab.
    """
    prompt = ex[prompt_key]
    chosen_ids, topk_ids, bucket_logits = _extract_rollout_teacher_info(ex, rollout_key=rollout_key)

    # Prompt tokens
    p_ids = tokenizer.encode(prefix + prompt + suffix, add_special_tokens=False)

    # Truncate if needed. Ensure room for at least 1 generated token.
    max_prompt = max(1, max_len - len(chosen_ids) - 1)
    if len(p_ids) > max_prompt:
        p_ids = p_ids[-max_prompt:]

    # If the generated part itself is longer than the remaining budget, keep only the prefix steps.
    max_gen = max(0, max_len - len(p_ids))
    if max_gen < len(chosen_ids):
        chosen_ids = chosen_ids[:max_gen]
        topk_ids = topk_ids[:max_gen]
        bucket_logits = bucket_logits[:max_gen]

    input_ids = p_ids + chosen_ids

    # Labels: mask prompt part with -100, supervise on generated part
    labels = [-100] * len(p_ids) + chosen_ids

    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "teacher_topk_ids": topk_ids,          # List[S][K]
        "teacher_bucket_logits": bucket_logits # List[S][K+1]
    }


class _SoftKDDataset(Dataset):
    def __init__(self, items: Sequence[Dict[str, Any]]):
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def build_softkd_train_val_from_stage_jsonl(
    jsonl_path: str,
    tokenizer,
    max_len: int,
    prefix: str = "",
    suffix: str = "",
    val_ratio: float = 0.01,
    limit: int = -1,
    seed: int = 42,
    prompt_key: str = "prompt",
    rollout_key: str = "rollout",
) -> Tuple[Dataset, Dataset]:
    items = load_jsonl_prompt_rollout(jsonl_path, limit=limit)

    # Build examples
    built: List[Dict[str, Any]] = []
    for ex in items:
        if rollout_key not in ex or not ex[rollout_key]:
            continue
        built.append(
            build_softkd_example(
                ex,
                tokenizer=tokenizer,
                max_len=max_len,
                prefix=prefix,
                suffix=suffix,
                prompt_key=prompt_key,
                rollout_key=rollout_key,
            )
        )

    # Split train/val
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(built), generator=g).tolist()
    built = [built[i] for i in perm]

    n_val = max(1, int(len(built) * val_ratio)) if len(built) > 1 else 0
    val_items = built[:n_val]
    train_items = built[n_val:]

    return _SoftKDDataset(train_items), _SoftKDDataset(val_items)

# def _bucket_logits_from_full(
#      full_logits: torch.Tensor,   # [N, V]
#      topk_ids: torch.Tensor,      # [N, K]
#  ) -> torch.Tensor:
#      """把 full vocab logits 压成 K+1 bucket logits（TopK + Others logsumexp）。"""
#      topk = full_logits.gather(-1, topk_ids)  # [N, K]
#      mask = torch.zeros_like(full_logits, dtype=torch.bool)
#      mask.scatter_(1, topk_ids, True)
#      others = torch.logsumexp(full_logits.masked_fill(mask, float("-inf")), dim=-1)  # [N]
#      return torch.cat([topk, others[:, None]], dim=-1)  # [N, K+1]
def _bucket_logits_from_full(
    full_logits: torch.Tensor,   # [N, V]
    topk_ids: torch.Tensor,      # [N, K]
    chunk_size: int = 256,
) -> torch.Tensor:
    """
    把 full vocab logits 压成 K+1 bucket logits（TopK + Others）。
    注意：不要对 topk_ids 做任何 inplace 操作。
    """
    N, V = full_logits.shape
    outs = []

    for st in range(0, N, chunk_size):
        ed = min(st + chunk_size, N)

        full = full_logits[st:ed]                 # [n, V]
        idx = topk_ids[st:ed].clamp(0, V - 1)     # [n, K]  <-- 非 inplace！

        topk_logits = full.gather(dim=-1, index=idx)   # [n, K]

        total_lse = torch.logsumexp(full, dim=-1)      # [n]

        ratio = torch.exp(topk_logits.float() - total_lse.float().unsqueeze(-1)).sum(dim=-1)
        ratio = ratio.clamp(min=0.0, max=1.0 - 1e-6)

        others = total_lse.float() + torch.log1p(-ratio)   # [n]

        bucket = torch.cat([topk_logits.float(), others.unsqueeze(-1)], dim=-1)
        outs.append(bucket)

    return torch.cat(outs, dim=0)
# def _bucket_logits_from_full(
#     full_logits: torch.Tensor,   # [N, V]
#     topk_ids: torch.Tensor,      # [N, K]
# ) -> torch.Tensor:
#     """把 full vocab logits 压成 K+1 bucket logits（TopK + Others logsumexp）。"""
#     topk = full_logits.gather(-1, topk_ids)          # [N, K]
#
#     all_lse = torch.logsumexp(full_logits, dim=-1)   # [N]
#     topk_lse = torch.logsumexp(topk, dim=-1)         # [N]
#
#     # 理论上 topk_lse <= all_lse；clamp 是为了数值安全
#     delta = (topk_lse - all_lse).clamp_max(0)
#
#     # log(exp(all_lse) - exp(topk_lse))
#     others = all_lse + torch.log1p(-torch.exp(delta))   # [N]
#
#     return torch.cat([topk, others[:, None]], dim=-1)   # [N, K+1]
# def _bucket_logits_from_full(full_logits, safe_topk, chunk_size=256):
#
#     N, V = full_logits.shape
#     K = safe_topk.shape[1]
#
#     outs = []
#
#     for st in range(0, N, chunk_size):
#         ed = min(st + chunk_size, N)
#
#         # 不要 full.float() 整块复制
#         full = full_logits[st:ed]        # [n, V]
#         idx = safe_topk[st:ed]           # [n, K]
#
#         # 取 topk 对应 logits
#         topk_logits = full.gather(dim=-1, index=idx)   # [n, K]
#
#         # reduction 后再转 float32，比整块 full.float() 省很多
#         total_lse = torch.logsumexp(full, dim=-1).float()         # [n]
#         selected_lse = torch.logsumexp(topk_logits, dim=-1).float()  # [n]
#
#         # others = log(exp(total) - exp(selected))
#         diff = selected_lse - total_lse
#
#         # 数值稳定：selected 接近 total 时，others -> -inf
#         log1m = torch.where(
#             diff < -1e-6,
#             torch.log1p(-torch.exp(diff)),
#             torch.full_like(diff, float("-inf"))
#         )
#         others = total_lse + log1m   # [n]
#
#         bucket = torch.cat([topk_logits.float(), others.unsqueeze(-1)], dim=-1)
#         outs.append(bucket)
#
#     return torch.cat(outs, dim=0)


# from typing import List
# import torch
#
#
def layer_bucket_logits_from_hidden_states(
    coarse_head: torch.nn.Module,
    hidden_states: List[torch.Tensor],  # len = n_layers+1, each [B, L, H]
    pred_pos: torch.Tensor,             # [B, S]
    teacher_topk_ids: torch.Tensor,     # [B, S, K] (可能含 -1 padding)
    token_chunk_size: int = 1,
) -> torch.Tensor:
    """
    计算每层在 pred_pos 的 bucket logits（TopK+others），输出 [B, S, n_layers, K+1]。

    低显存版：
      - 不再一次性做 full = coarse_head(h_sel) 其中 h_sel.shape = [B*S, H]
      - 改成按 token_chunk_size 分块做 coarse_head
    """
    device = pred_pos.device
    B, S = pred_pos.shape
    K = teacher_topk_ids.shape[-1]
    n_layers = len(hidden_states) - 1

    if n_layers <= 0:
        raise ValueError("hidden_states 长度必须至少为 2（包含 embedding 层和至少一层 hidden state）")

    if token_chunk_size <= 0:
        raise ValueError("token_chunk_size 必须大于 0")

    # seq len
    L = hidden_states[1].shape[1]

    # ---- 1) pred_pos 防越界：clamp 到 [0, L-1] ----
    pos = pred_pos.clamp(min=0, max=L - 1)
    batch_idx = torch.arange(B, device=device)[:, None].expand(B, S)  # [B,S]
    bflat = batch_idx.reshape(-1)  # [B*S]
    pflat = pos.reshape(-1)        # [B*S]

    # ---- 2) topk ids 防越界：先把 -1 pad 改成 0；后面再按 V clamp_max ----
    topk_flat = teacher_topk_ids.reshape(-1, K)
    topk_flat = topk_flat.clamp_min(0)  # 把 -1 变成 0（后面 loss 会 mask 掉这些无效步）

    # coarse_head 只搬一次，避免每层重复 to()
    ref_h = hidden_states[1]
    coarse_head = coarse_head.to(device=ref_h.device, dtype=ref_h.dtype)

    buckets_per_layer = []

    for i in range(n_layers):
        h = hidden_states[i + 1]        # [B, L, H]
        h_sel = h[bflat, pflat]         # [B*S, H]

        layer_bucket_chunks = []

        # 分块，避免一次性 full = coarse_head(h_sel) 生成 [B*S, V]
        for st in range(0, h_sel.shape[0], token_chunk_size):
            ed = min(st + token_chunk_size, h_sel.shape[0])

            h_chunk = h_sel[st:ed]              # [Nc, H]
            topk_chunk = topk_flat[st:ed]       # [Nc, K]

            full_chunk = coarse_head(h_chunk)   # [Nc, V]
            V = full_chunk.shape[-1]

            # 再按 V clamp_max，避免 teacher_topk_ids 里有奇怪的大 id
            safe_topk = topk_chunk.clamp_max(V - 1)

            # _bucket_logits_from_full: [Nc, V] -> [Nc, K+1]
            bucket_chunk = _bucket_logits_from_full(full_chunk.float(), safe_topk)

            layer_bucket_chunks.append(bucket_chunk)

            del h_chunk, topk_chunk, full_chunk, safe_topk, bucket_chunk

        layer_bucket = torch.cat(layer_bucket_chunks, dim=0)  # [B*S, K+1]
        buckets_per_layer.append(layer_bucket)

        del h_sel, layer_bucket_chunks, layer_bucket

    out = torch.stack(buckets_per_layer, dim=0).permute(1, 0, 2)  # [B*S, n_layers, K+1]
    return out.reshape(B, S, n_layers, K + 1).to(device=device)


#### version 2

# def _extract_weight_bias_for_bucket(head: torch.nn.Module) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
#     """
#     尽量从 coarse_head 中提取 [V,H] 的 weight 和 [V] 的 bias。
#     仅用于精确分块 bucket 计算。
#     """
#     if isinstance(head, torch.nn.Linear):
#         return head.weight, head.bias
#
#     if isinstance(head, torch.nn.Embedding):
#         return head.weight, None
#
#     w = getattr(head, "weight", None)
#     b = getattr(head, "bias", None)
#     if isinstance(w, torch.Tensor) and w.dim() == 2:
#         return w, b if isinstance(b, torch.Tensor) else None
#
#     return None, None


# def layer_bucket_logits_from_hidden_states(
#     coarse_head: torch.nn.Module,
#     hidden_states: List[torch.Tensor],  # len = n_layers+1, each [B, L, H]
#     pred_pos: torch.Tensor,             # [B, S]
#     teacher_topk_ids: torch.Tensor,     # [B, S, K] (可能含 -1 padding)
#     token_chunk_size: int = 1,
#     vocab_chunk_size: int = 2048,
# ) -> torch.Tensor:
#     """
#     精确版、低峰值显存版：
#       - 返回形状与原版完全一致: [B, S, n_layers, K+1]
#       - bucket 定义与 _bucket_logits_from_full 完全一致
#       - 不 detach hidden_states
#       - 不需要一次性显式构造 [Nc, V] 的 full logits（对 Linear/Embedding head）
#     """
#     device = pred_pos.device
#     B, S = pred_pos.shape
#     K = teacher_topk_ids.shape[-1]
#     n_layers = len(hidden_states) - 1
#
#     if n_layers <= 0:
#         raise ValueError("hidden_states 长度必须至少为 2（embedding 层 + 至少一层 hidden state）")
#     if token_chunk_size <= 0:
#         raise ValueError("token_chunk_size 必须 > 0")
#     if vocab_chunk_size <= 0:
#         raise ValueError("vocab_chunk_size 必须 > 0")
#
#     L = hidden_states[1].shape[1]
#
#     # ---- 1) pred_pos 防越界：与原逻辑一致 ----
#     pos = pred_pos.clamp(min=0, max=L - 1)
#     batch_idx = torch.arange(B, device=device)[:, None].expand(B, S)  # [B,S]
#     bflat = batch_idx.reshape(-1)  # [B*S]
#     pflat = pos.reshape(-1)        # [B*S]
#
#     # ---- 2) topk ids 防越界：与原逻辑一致 ----
#     topk_flat = teacher_topk_ids.reshape(-1, K).clamp_min(0)  # [B*S,K]
#
#     # coarse_head 只搬一次，避免每层重复 to()
#     ref_h = hidden_states[1]
#     coarse_head = coarse_head.to(device=ref_h.device, dtype=ref_h.dtype)
#
#     # 尝试走“精确分块、不显式 full-vocab”路径
#     weight, bias = _extract_weight_bias_for_bucket(coarse_head)
#
#     buckets_per_layer = []
#
#     for li in range(n_layers):
#         h = hidden_states[li + 1]         # [B,L,H]
#         h_sel = h[bflat, pflat]           # [B*S,H]
#
#         layer_bucket_chunks = []
#
#         # ---------- fallback ----------
#         # 如果 coarse_head 不是线性/embedding 头，退回原始语义：
#         # 仍然按 token_chunk_size 分块，但每块显式算 full logits。
#         if weight is None:
#             for st in range(0, h_sel.shape[0], token_chunk_size):
#                 ed = min(st + token_chunk_size, h_sel.shape[0])
#
#                 h_chunk = h_sel[st:ed]           # [Nc,H]
#                 topk_chunk = topk_flat[st:ed]    # [Nc,K]
#
#                 full_chunk = coarse_head(h_chunk)  # [Nc,V]
#                 V = full_chunk.shape[-1]
#                 safe_topk = topk_chunk.clamp_max(V - 1)
#
#                 bucket_chunk = _bucket_logits_from_full(full_chunk.float(), safe_topk)
#                 layer_bucket_chunks.append(bucket_chunk)
#
#                 del h_chunk, topk_chunk, full_chunk, safe_topk, bucket_chunk
#
#         # ---------- exact chunked path ----------
#         else:
#             V = weight.shape[0]
#             safe_topk_flat = topk_flat.clamp_max(V - 1)
#
#             for st in range(0, h_sel.shape[0], token_chunk_size):
#                 ed = min(st + token_chunk_size, h_sel.shape[0])
#
#                 h_chunk = h_sel[st:ed]                     # [Nc,H]
#                 topk_chunk = safe_topk_flat[st:ed]        # [Nc,K]
#                 Nc = h_chunk.shape[0]
#                 H = h_chunk.shape[1]
#
#                 # ---- A) 精确 topk logits，保留重复 id 的重复项 ----
#                 flat_idx = topk_chunk.reshape(-1)  # [Nc*K]
#                 topk_w = weight.index_select(0, flat_idx).view(Nc, K, H)  # [Nc,K,H]
#                 topk_logits = torch.einsum("nkh,nh->nk", topk_w, h_chunk)  # [Nc,K]
#                 if bias is not None:
#                     topk_b = bias.index_select(0, flat_idx).view(Nc, K)
#                     topk_logits = topk_logits + topk_b
#
#                 # ---- B) 精确 others = logsumexp(full.masked_fill(mask, -inf)) ----
#                 # 这里必须按“mask union”语义做，才能与原版 _bucket_logits_from_full 完全一致。
#                 others_lse = None
#
#                 for vst in range(0, V, vocab_chunk_size):
#                     ved = min(vst + vocab_chunk_size, V)
#                     vlen = ved - vst
#
#                     logits_tile = F.linear(
#                         h_chunk,
#                         weight[vst:ved],
#                         None if bias is None else bias[vst:ved],
#                     )  # [Nc, vlen]
#
#                     # local_mask: 当前 vocab tile 中，哪些列属于 topk 集合
#                     in_tile = (topk_chunk >= vst) & (topk_chunk < ved)   # [Nc,K]
#                     if in_tile.any():
#                         local_ids = (topk_chunk - vst).masked_fill(~in_tile, 0)  # [Nc,K]
#
#                         # 与原版 scatter mask 语义一致：重复 topk id 只屏蔽一次
#                         mask_tile = torch.zeros((Nc, vlen), dtype=torch.bool, device=logits_tile.device)
#                         mask_tile.scatter_(1, local_ids, in_tile)
#
#                         logits_tile = logits_tile.masked_fill(mask_tile, float("-inf"))
#
#                         del local_ids, mask_tile
#
#                     tile_lse = torch.logsumexp(logits_tile.float(), dim=-1)  # [Nc]
#                     others_lse = tile_lse if others_lse is None else torch.logaddexp(others_lse, tile_lse)
#
#                     del logits_tile, tile_lse, in_tile
#
#                 bucket_chunk = torch.cat([topk_logits.float(), others_lse[:, None]], dim=-1)  # [Nc,K+1]
#                 layer_bucket_chunks.append(bucket_chunk)
#
#                 del h_chunk, topk_chunk, topk_logits, others_lse, bucket_chunk, flat_idx, topk_w
#                 if bias is not None:
#                     del topk_b
#
#         layer_bucket = torch.cat(layer_bucket_chunks, dim=0)  # [B*S,K+1]
#         buckets_per_layer.append(layer_bucket)
#
#         del h_sel, layer_bucket_chunks, layer_bucket
#
#     out = torch.stack(buckets_per_layer, dim=0).permute(1, 0, 2)  # [B*S,n_layers,K+1]
#     return out.reshape(B, S, n_layers, K + 1).to(device=device)


@dataclass
class SoftKDCollator:
    """Pad variable-length input + teacher TopK tensors.

    Produces:
      input_ids: (B, L)
      attention_mask: (B, L)
      labels: (B, L)
      teacher_topk_ids: (B, S, K)
      teacher_bucket_logits: (B, S, K+1)

    Padding values:
      input_ids: pad_token_id
      labels: -100
      teacher_topk_ids: -1
      teacher_bucket_logits: -1e9 (so softmax ~0)
    """

    pad_token_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        bs = len(features)
        max_L = max(len(x["input_ids"]) for x in features)
        max_S = max(len(x["teacher_topk_ids"]) for x in features)
        K = len(features[0]["teacher_topk_ids"][0])

        input_ids = torch.full((bs, max_L), self.pad_token_id, dtype=torch.long)
        attn = torch.zeros((bs, max_L), dtype=torch.long)
        labels = torch.full((bs, max_L), -100, dtype=torch.long)

        teacher_topk_ids = torch.full((bs, max_S, K), -1, dtype=torch.long)
        teacher_bucket_logits = torch.full((bs, max_S, K + 1), -1e9, dtype=torch.float32)

        for i, x in enumerate(features):
            L = len(x["input_ids"])
            S = len(x["teacher_topk_ids"])

            input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
            labels[i, :L] = torch.tensor(x["labels"], dtype=torch.long)

            teacher_topk_ids[i, :S, :K] = torch.tensor(x["teacher_topk_ids"], dtype=torch.long)
            teacher_bucket_logits[i, :S, :K + 1] = torch.tensor(x["teacher_bucket_logits"], dtype=torch.float32)

        return {
            "input_ids": input_ids,
            "attention_mask": attn,
            "labels": labels,
            "teacher_topk_ids": teacher_topk_ids,
            "teacher_bucket_logits": teacher_bucket_logits,
        }

# def layer_bucket_logits_from_hidden_states(
#     coarse_head: torch.nn.Module,
#     hidden_states: List[torch.Tensor],  # len = n_layers+1, each [B, L, H]
#     pred_pos: torch.Tensor,             # [B, S]
#     teacher_topk_ids: torch.Tensor,     # [B, S, K] (可能含 -1 padding)
# ) -> torch.Tensor:
#     """计算每层在 pred_pos 的 bucket logits（TopK+others），输出 [B, S, n_layers, K+1]。"""
#     device = pred_pos.device
#     B, S = pred_pos.shape
#     K = teacher_topk_ids.shape[-1]
#     n_layers = len(hidden_states) - 1
#     # seq len
#     L = hidden_states[1].shape[1]
#     # ---- 1) pred_pos 防越界：clamp 到 [0, L-1] ----
#     pos = pred_pos.clamp(min=0, max=L - 1)
#     batch_idx = torch.arange(B, device=device)[:, None].expand(B, S)  # [B,S]
#     bflat = batch_idx.reshape(-1)  # [B*S]
#     pflat = pos.reshape(-1)        # [B*S]
#     # ---- 2) topk ids 防越界：先把 -1 pad 改成 0；后面再按 V clamp_max ----
#     topk_flat = teacher_topk_ids.reshape(-1, K)
#     topk_flat = topk_flat.clamp_min(0)  # 把 -1 变成 0（后面 loss 会 mask 掉这些无效步）
#     buckets_per_layer = []
#     for i in range(n_layers):
#         h = hidden_states[i + 1]        # [B,L,H]
#         h_sel = h[bflat, pflat]         # [B*S, H]
#         # coarse_head 对齐 device/dtype（coarse_head 是 copy 冻结，不影响原模型）
#         coarse_head = coarse_head.to(device=h_sel.device, dtype=h_sel.dtype)
#         full = coarse_head(h_sel)       # [B*S, V]
#         V = full.shape[-1]
#         # 再按 V clamp_max，避免 teacher_topk_ids 里有奇怪的大 id（极少但保险）
#         safe_topk = topk_flat.clamp_max(V - 1)
#         bucket = _bucket_logits_from_full(full.float(), safe_topk)  # [B*S, K+1]
#         buckets_per_layer.append(bucket)
#     out = torch.stack(buckets_per_layer, dim=0).permute(1, 0, 2)  # [B*S, n_layers, K+1]
#     return out.reshape(B, S, n_layers, K + 1).to(device=device)


def _kl_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """KL(softmax(p)||softmax(q))，返回 [N]"""
    logp = F.log_softmax(p_logits, dim=-1)
    p = logp.exp()
    logq = F.log_softmax(q_logits, dim=-1)
    return torch.sum(p * (logp - logq), dim=-1)
def alpha_weight(layer_id: torch.Tensor, L: int, beta: float, max_w: float = 50.0) -> torch.Tensor:
    num = (layer_id.float() + 1.0)
    den = (L - (layer_id.float() + 1.0)).clamp_min(1.0)
    w = (num / den).pow(beta)
    return w.clamp_max(max_w)
class SoftKDTrainer(Trainer):
    """Trainer that adds per-token KL(teacher||student) on a bucketed (TopK+others) distribution."""

    def __init__(
            self,
            *args,
            kd_temperature: float = 1.0,
            kd_alpha: float = 1.0,
            vf_net: Optional[torch.nn.Module] = None,  # ✅ 关键：加默认值
            vf_ckpt_path: Optional[str] = None,
            coarse_head: Optional[torch.nn.Module] = None,
            vf_layer_alpha: float = 0.1,
            vf_layer_n_euler: int = 1,
            vf_layer_tau: float = 2.0,
            vf_layer_beta: float = 0.5,
            vf_layer_max_w: float = 10.0,  # ✅ 同上
            c_dim: int = 2048,
            **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.kd_temperature = float(kd_temperature)
        self.kd_alpha = float(kd_alpha)

        self.vf_layer_alpha = float(vf_layer_alpha)
        self.vf_layer_n_euler = int(vf_layer_n_euler)
        self.vf_layer_tau = float(vf_layer_tau)
        self.vf_layer_beta = float(vf_layer_beta)
        self.vf_layer_max_w = float(vf_layer_max_w)

        self.c_dim = int(c_dim)
        self.coarse_head = coarse_head

        if vf_net is None and vf_ckpt_path is not None:
            from utils.vf_loader import load_frozen_vf
            dev = str(self.args.device) if hasattr(self, "args") and self.args is not None else "cuda"
            self.vf_net, _ = load_frozen_vf(vf_ckpt_path, device=dev, dtype=torch.float16,c_dim = self.c_dim)
        else:
            self.vf_net = vf_net
    @staticmethod
    def _student_bucket_logits(
        logits: torch.Tensor,          # (B, L, V)
        positions: torch.Tensor,       # (B, S)
        topk_ids: torch.Tensor,        # (B, S, K)
    ) -> torch.Tensor:

        B, L, V = logits.shape
        B2, S = positions.shape
        assert B == B2

        device = logits.device

        # logsumexp over vocab for all positions
        lse_all = torch.logsumexp(logits, dim=-1)  # (B, L)
        pos = positions.clamp(0, L - 1)
        lse = lse_all.gather(1, pos)               # (B, S)

        # Gather topk logits
        B_idx = torch.arange(B, device=device)[:, None, None]
        S_idx = pos[:, :, None]

        safe_topk = topk_ids.clamp(min=0)
        topk_logits = logits[B_idx, S_idx, safe_topk]  # (B, S, K)

        # ratio = sum exp(topk - lse) = prob mass of topk under student
        ratio = torch.exp(topk_logits - lse[:, :, None]).sum(dim=-1)  # (B, S)
        ratio = ratio.clamp(min=0.0, max=1.0 - 1e-6)
        others = lse + torch.log1p(-ratio)  # (B, S)

        return torch.cat([topk_logits, others[:, :, None]], dim=-1)


    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute loss for SoftKD.

        Notes on alignment:
        - For causal LM, logits at position t predict the token at position t+1.
        - Therefore, for a target token located at absolute index j in `labels`,
          the corresponding prediction logits are at index j-1.
        """
        # ---- pop teacher fields (not consumed by model.forward) ----
        teacher_topk_ids = inputs.pop("teacher_topk_ids")          # [B, S, K]
        teacher_bucket_logits = inputs.pop("teacher_bucket_logits")# [B, S, K+1] (last = others bucket)
        labels = inputs.pop("labels")                              # [B, L]  # labels is orical text

        # ---- CE loss (use model's built-in shifting to match standard Trainer) ----
        outputs = model(**inputs, labels=labels, output_hidden_states=True, return_dict=True)
        ce_loss = outputs.loss
        logits = outputs.logits  # [B, L, V]
        hidden_states = outputs.hidden_states

        # If alpha==0, behave exactly like standard SFT
        alpha = float(getattr(self, "kd_alpha", 0.0))
        if alpha <= 0.0:
            loss = ce_loss
            return (loss, outputs) if return_outputs else loss

        # ---- build masks / positions for KD ----
        B, L = labels.shape
        device = labels.device

        # where target tokens live (prompt part is -100)
        label_mask = labels.ne(-100)          # [B, L]
        num_gen = label_mask.long().sum(dim=1)  # [B]
        has_gen = num_gen.gt(0)

        # index of first generated token in the full sequence (absolute label index)
        # (if no generated token, argmax -> 0, but we gate with has_gen)
        label_start = label_mask.float().argmax(dim=1)  # [B]

        # teacher steps
        B2, S, K = teacher_topk_ids.shape
        assert B2 == B, "teacher_topk_ids batch mismatch"

        step_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, S)  # [B, S]

        # prediction positions in logits for each step (off-by-one fix!)
        # step 0 predicts token at label_start, using logits at label_start-1
        pred_pos = (label_start.unsqueeze(1) - 1) + step_ids  # [B, S]

        # valid steps: within generated length, within sequence bounds, and teacher step not padded
        within_gen = step_ids.lt(num_gen.unsqueeze(1))                         # [B, S]
        within_seq = pred_pos.ge(0) & pred_pos.lt(L)                           # [B, S]
        teacher_step_mask = teacher_topk_ids[..., 0].ne(-1)                  # [B, S]
        valid = within_gen & within_seq & teacher_step_mask & has_gen.unsqueeze(1)  # [B, S]

        denom = valid.float().sum().clamp_min(1.0)

        # ---- KD loss over K+1 buckets (top-k + others) ----
        # student bucket logits: [B, S, K+1]
        student_bucket_logits = self._student_bucket_logits(
            logits=logits, topk_ids=teacher_topk_ids, positions=pred_pos
        )

        # temperature scaling
        T = float(getattr(self, "kd_temperature", 1.0))
        student_log_probs = F.log_softmax(student_bucket_logits / T, dim=-1)   # [B, S, K+1]
        teacher_probs = F.softmax(teacher_bucket_logits / T, dim=-1)           # [B, S, K+1]

        # KL(teacher || student)
        kd_per_step = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)  # [B, S]
        kd_loss = (kd_per_step * valid.float()).sum() / denom
        kd_loss = kd_loss * (T ** 2)

        # ---- final ----
        loss = (1.0 - alpha) * ce_loss + alpha * kd_loss
        # ours flow
        if float(getattr(self, "vf_layer_alpha", 0.0)) > 0.0 and getattr(self, "vf_net", None) is not None:
            if self.coarse_head is None:
                # 没有 probe head 就跳过，避免 None 报错
                return (loss, outputs) if return_outputs else loss

            # layer_bucket: [B,S,n_layers,K+1], n_layers = len(hidden_states)-1 (不含 embedding 层0)
            # modify
            # layer_bucket = layer_bucket_logits_from_hidden_states(
            #     coarse_head=self.coarse_head,
            #     hidden_states=list(hidden_states),
            #     pred_pos=pred_pos,
            #     teacher_topk_ids=teacher_topk_ids,
            #     valid_mask=valid,
            #     token_chunk_size=1,
            #     vocab_chunk_size=1024,
            #     compact=False,
            # )

            layer_bucket = layer_bucket_logits_from_hidden_states(
                coarse_head=self.coarse_head,
                hidden_states=list(hidden_states),
                pred_pos=pred_pos,
                teacher_topk_ids=teacher_topk_ids,
            )

            n_layers = layer_bucket.shape[2]
            D = layer_bucket.shape[3]  # K+1

            # 至少要有 i->i+1 的 transition
            if n_layers >= 2:
                # flatten valid mask for [B*S]
                valid_bs = valid.reshape(-1)  # [B*S]
                Nv_steps = int(valid_bs.sum().item())
                if Nv_steps > 0:
                    # x_i, x_{i+1} : [B,S,n_layers-1,D]
                    x_i_all = layer_bucket[:, :, : n_layers - 1, :]  # [B,S,n_layers-1,D]
                    x_tgt_all = layer_bucket[:, :, 1:, :]  # [B,S,n_layers-1,D]

                    # reshape to [B*S, n_layers-1, D], then keep valid steps only -> [Nv, n_layers-1, D]
                    x_i = x_i_all.reshape(B * S, n_layers - 1, D)[valid_bs]
                    x_tgt = x_tgt_all.reshape(B * S, n_layers - 1, D)[valid_bs]

                    # history_c: 用每层对应 token 的 hidden state（作为 conditioning）
                    # 取 hidden_states[1..n_layers]，每层在 pred_pos 位置的向量
                    # hidden_states[1] shape: [B,L,H]
                    Hdim = hidden_states[1].shape[-1]
                    seqL = hidden_states[1].shape[1]
                    pos = pred_pos.clamp(min=0, max=seqL - 1)  # [B,S]
                    pflat = pos.reshape(-1)  # [B*S]
                    bflat = torch.arange(B, device=device)[:, None].expand(B, S).reshape(-1)

                    hs_per_layer = []
                    for li in range(n_layers):
                        # modify
                        hs_per_layer.append(hidden_states[li + 1][bflat, pflat])
                    hs = torch.stack(hs_per_layer, dim=1)  # [B*S,n_layers,H]
                    hs_i = hs[:, : n_layers - 1, :][valid_bs]  # [Nv,n_layers-1,H]

                    # layer ids 0..n_layers-2 for each transition
                    layer_ids = torch.arange(n_layers - 1, device=device, dtype=torch.long)  # [n_layers-1]
                    layer_ids = layer_ids.unsqueeze(0).expand(hs_i.shape[0], n_layers - 1)  # [Nv,n_layers-1]

                    # layer_emb: 简单标量 time embedding (Nv,n_layers-1,1)
                    layer_emb = (layer_ids.float() / float(max(1, n_layers))).unsqueeze(-1)

                    # flatten transitions into [M,*], M = Nv*(n_layers-1)
                    Nv = hs_i.shape[0]
                    M = Nv * (n_layers - 1)

                    x_in = x_i.reshape(M, D)
                    x_gt = x_tgt.reshape(M, D).detach()
                    c_in = hs_i.reshape(M, Hdim)
                    e_in = layer_emb.reshape(M, 1)
                    lid = layer_ids.reshape(M)

                    # ensure vf_net on right device/dtype
                    dev = x_in.device
                    try:
                        vf_dtype = next(self.vf_net.parameters()).dtype
                    except StopIteration:
                        vf_dtype = x_in.dtype
                    self.vf_net = self.vf_net.to(device=dev, dtype=vf_dtype)

                    x_pred = vf_predict_next_layer_logits(
                        self.vf_net,
                        x_layer=x_in,
                        layer_id=lid,
                        history_c=c_in,
                        layer_emb=e_in,
                        n_layers=n_layers,
                        n_euler=int(getattr(self, "vf_layer_n_euler", 1)),
                    ).float()

                    tau = max(1e-6, float(getattr(self, "vf_layer_tau", 1.0)))

                    # KL between target and predicted logits distribution (bucket space)
                    # vf_each = _kl_logits((x_gt / tau), (x_pred / tau)).float()  # [M]
                    x_in_c = center_logits(x_in.float())
                    x_gt_c = center_logits(x_gt.float())
                    x_pred_c = center_logits(x_pred.float())
                    delta_pr = x_gt_c - x_in_c  # [M, D]
                    delta_gt = x_pred_c - x_in_c  # [M, D]


                    # delta_pr = x_gt - x_in  # [M, D]
                    # delta_gt = x_pred - x_in  # [M, D]
                    vf_each = 1.0 - F.cosine_similarity(delta_pr, delta_gt, dim=-1)  # [M]
                    # 可选：把数值稳定一下（cosine 可能因数值误差略超界）
                    vf_each = vf_each.clamp(0.0, 2.0)

                    # weight deeper layers more
                    beta = float(getattr(self, "vf_layer_beta", 1.0))
                    max_w = float(getattr(self, "vf_layer_max_w", 50.0))
                    w = alpha_weight(lid, L=n_layers, beta=beta, max_w=max_w).to(vf_each.dtype)  # [M]

                    vf_loss = (w * vf_each).sum() / w.sum().clamp_min(1e-9)
                    vf_loss = vf_loss

                    loss = loss + float(getattr(self, "vf_layer_alpha", 0.0)) * vf_loss


        # one-hot flow
        # if float(getattr(self, "vf_layer_alpha", 0.0)) > 0.0:
        #     if self.coarse_head is None:
        #         return (loss, outputs) if return_outputs else loss
        #
        #     topk_target, in_topk = _topk_hard_targets_from_labels(
        #         labels=labels,
        #         pred_pos=pred_pos,
        #         teacher_topk_ids=teacher_topk_ids,
        #     )
        #
        #     valid_topk = valid & in_topk
        #     valid_idx = valid_topk.nonzero(as_tuple=True)
        #
        #     if valid_idx[0].numel() > 0:
        #         b_idx, s_idx = valid_idx
        #
        #         seqL = hidden_states[1].shape[1]
        #         pos = pred_pos.clamp(min=0, max=seqL - 1)
        #         p_idx = pos[b_idx, s_idx]  # [Nv]
        #         topk_ids_valid = teacher_topk_ids[b_idx, s_idx]  # [Nv,K]
        #         tgt_valid = topk_target[b_idx, s_idx]  # [Nv]
        #
        #         n_layers = len(hidden_states) - 1
        #         start_li = max(0, n_layers - 4)  # 只训最后4层，建议保留
        #
        #         num = logits.new_zeros(())
        #         den = logits.new_zeros(())
        #
        #         head = self.coarse_head.to(device=hidden_states[1].device, dtype=hidden_states[1].dtype)
        #         W = head.weight
        #         BIAS = getattr(head, "bias", None)
        #
        #         for li in range(start_li, n_layers):
        #             h_sel = hidden_states[li + 1][b_idx, p_idx]  # [Nv,H]
        #             Nv, K = topk_ids_valid.shape
        #             H = h_sel.shape[-1]
        #
        #             flat_idx = topk_ids_valid.clamp_min(0).reshape(-1)
        #             topk_w = W.index_select(0, flat_idx).view(Nv, K, H)
        #             topk_logits = torch.einsum("nkh,nh->nk", topk_w, h_sel)
        #             if BIAS is not None:
        #                 topk_b = BIAS.index_select(0, flat_idx).view(Nv, K)
        #                 topk_logits = topk_logits + topk_b
        #
        #             ce_each = F.cross_entropy(topk_logits.float(), tgt_valid, reduction="none")
        #
        #             lid = torch.full((ce_each.shape[0],), li, device=device, dtype=torch.long)
        #             w = alpha_weight(
        #                 lid,
        #                 L=n_layers,
        #                 beta=float(getattr(self, "vf_layer_beta", 1.0)),
        #                 max_w=float(getattr(self, "vf_layer_max_w", 50.0)),
        #             ).to(ce_each.dtype)
        #
        #             num = num + (w * ce_each).sum()
        #             den = den + w.sum()
        #
        #         layer_topk_loss = num / den.clamp_min(1e-9)
        #         loss = loss + float(getattr(self, "vf_layer_alpha", 0.0)) * layer_topk_loss

        ## shuffle flow
        # if float(getattr(self, "vf_layer_alpha", 0.0)) > 0.0 and getattr(self, "vf_net", None) is not None:
        #     if self.coarse_head is None:
        #         return (loss, outputs) if return_outputs else loss
        #
        #     layer_bucket = layer_bucket_logits_from_hidden_states(
        #         coarse_head=self.coarse_head,
        #         hidden_states=list(hidden_states),
        #         pred_pos=pred_pos,
        #         teacher_topk_ids=teacher_topk_ids,
        #     )
        #
        #     n_layers = layer_bucket.shape[2]
        #     D = layer_bucket.shape[3]  # K+1
        #
        #     if n_layers >= 2:
        #         valid_bs = valid.reshape(-1)  # [B*S]
        #         Nv_steps = int(valid_bs.sum().item())
        #
        #         if Nv_steps > 0:
        #             x_i_all = layer_bucket[:, :, : n_layers - 1, :]  # [B,S,n_layers-1,D]
        #             x_tgt_all = layer_bucket[:, :, 1:, :]  # [B,S,n_layers-1,D]
        #
        #             x_i = x_i_all.reshape(B * S, n_layers - 1, D)[valid_bs]
        #             x_tgt = x_tgt_all.reshape(B * S, n_layers - 1, D)[valid_bs]
        #
        #             Hdim = hidden_states[1].shape[-1]
        #             seqL = hidden_states[1].shape[1]
        #             pos = pred_pos.clamp(min=0, max=seqL - 1)  # [B,S]
        #             pflat = pos.reshape(-1)  # [B*S]
        #             bflat = torch.arange(B, device=device)[:, None].expand(B, S).reshape(-1)
        #
        #             hs_per_layer = []
        #             for li in range(n_layers):
        #                 hs_per_layer.append(hidden_states[li + 1][bflat, pflat])
        #
        #             hs = torch.stack(hs_per_layer, dim=1)  # [B*S,n_layers,H]
        #             hs_i = hs[:, : n_layers - 1, :][valid_bs]  # [Nv,n_layers-1,H]
        #
        #             layer_ids = torch.arange(n_layers - 1, device=device, dtype=torch.long)
        #             layer_ids = layer_ids.unsqueeze(0).expand(hs_i.shape[0], n_layers - 1)  # [Nv,n_layers-1]
        #
        #             layer_emb = (layer_ids.float() / float(max(1, n_layers))).unsqueeze(-1)
        #
        #             Nv = hs_i.shape[0]
        #             M = Nv * (n_layers - 1)
        #
        #             x_in = x_i.reshape(M, D)
        #             x_gt = x_tgt.reshape(M, D).detach()
        #             c_in = hs_i.reshape(M, Hdim)
        #             e_in = layer_emb.reshape(M, 1)
        #             lid = layer_ids.reshape(M)
        #
        #             dev = x_in.device
        #             try:
        #                 vf_dtype = next(self.vf_net.parameters()).dtype
        #             except StopIteration:
        #                 vf_dtype = x_in.dtype
        #             self.vf_net = self.vf_net.to(device=dev, dtype=vf_dtype)
        #
        #             x_pred = vf_predict_next_layer_logits(
        #                 self.vf_net,
        #                 x_layer=x_in,
        #                 layer_id=lid,
        #                 history_c=c_in,
        #                 layer_emb=e_in,
        #                 n_layers=n_layers,
        #                 n_euler=int(getattr(self, "vf_layer_n_euler", 1)),
        #             ).float()
        #
        #             # ===== shuffled flow =====
        #             # 先得到 predicted flow，再在同一 layer 内打乱，破坏正确 correspondence
        #             delta_tgt = x_gt - x_in  # [M, D]
        #             delta_pred = x_pred - x_in  # [M, D]
        #
        #             delta_pred_shuf = delta_pred.clone()
        #
        #             if M > 1:
        #                 uniq_lid = torch.unique(lid)
        #                 for lv in uniq_lid.tolist():
        #                     idx = (lid == lv).nonzero(as_tuple=True)[0]
        #                     if idx.numel() > 1:
        #                         perm_local = torch.randperm(idx.numel(), device=device)
        #                         shuffled_idx = idx[perm_local]
        #
        #                         # 避免极小概率 identity
        #                         if bool((shuffled_idx == idx).all()):
        #                             shuffled_idx = torch.roll(idx, shifts=1)
        #
        #                         delta_pred_shuf[idx] = delta_pred[shuffled_idx]
        #
        #             vf_each = 1.0 - F.cosine_similarity(delta_tgt, delta_pred_shuf, dim=-1)
        #             vf_each = vf_each.clamp(0.0, 2.0)
        #
        #             beta = float(getattr(self, "vf_layer_beta", 1.0))
        #             max_w = float(getattr(self, "vf_layer_max_w", 50.0))
        #             w = alpha_weight(lid, L=n_layers, beta=beta, max_w=max_w).to(vf_each.dtype)
        #
        #             vf_loss = (w * vf_each).sum() / w.sum().clamp_min(1e-9)
        #             loss = loss + float(getattr(self, "vf_layer_alpha", 0.0)) * vf_loss

        ## noidse flow
        # if float(getattr(self, "vf_layer_alpha", 0.0)) > 0.0:
        #     if self.coarse_head is None:
        #         return (loss, outputs) if return_outputs else loss
        #
        #     layer_bucket = layer_bucket_logits_from_hidden_states(
        #         coarse_head=self.coarse_head,
        #         hidden_states=list(hidden_states),
        #         pred_pos=pred_pos,
        #         teacher_topk_ids=teacher_topk_ids,
        #     )
        #
        #     n_layers = layer_bucket.shape[2]
        #     D = layer_bucket.shape[3]  # K+1
        #
        #     if n_layers >= 2:
        #         valid_bs = valid.reshape(-1)  # [B*S]
        #         Nv_steps = int(valid_bs.sum().item())
        #
        #         if Nv_steps > 0:
        #             x_i_all = layer_bucket[:, :, : n_layers - 1, :]  # [B,S,n_layers-1,D]
        #             x_tgt_all = layer_bucket[:, :, 1:, :]  # [B,S,n_layers-1,D]
        #
        #             x_i = x_i_all.reshape(B * S, n_layers - 1, D)[valid_bs]
        #             x_tgt = x_tgt_all.reshape(B * S, n_layers - 1, D)[valid_bs]
        #
        #             Hdim = hidden_states[1].shape[-1]
        #             seqL = hidden_states[1].shape[1]
        #             pos = pred_pos.clamp(min=0, max=seqL - 1)
        #             pflat = pos.reshape(-1)
        #             bflat = torch.arange(B, device=device)[:, None].expand(B, S).reshape(-1)
        #
        #             hs_per_layer = []
        #             for li in range(n_layers):
        #                 hs_per_layer.append(hidden_states[li + 1][bflat, pflat])
        #
        #             hs = torch.stack(hs_per_layer, dim=1)
        #             hs_i = hs[:, : n_layers - 1, :][valid_bs]
        #
        #             layer_ids = torch.arange(n_layers - 1, device=device, dtype=torch.long)
        #             layer_ids = layer_ids.unsqueeze(0).expand(hs_i.shape[0], n_layers - 1)
        #
        #             Nv = hs_i.shape[0]
        #             M = Nv * (n_layers - 1)
        #
        #             x_in = x_i.reshape(M, D)
        #             x_gt = x_tgt.reshape(M, D).detach()
        #             lid = layer_ids.reshape(M)
        #
        #             # ===== random noise regularizer =====
        #             delta_tgt = x_gt - x_in  # [M, D]
        #
        #             noise_std = float(getattr(self, "vf_noise_std", 1.0))
        #             noise = torch.randn_like(delta_tgt)
        #
        #             # 用 target flow 的 RMS 对齐噪声量纲
        #             tgt_scale = delta_tgt.float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(delta_tgt.dtype)
        #             delta_noise = noise_std * tgt_scale * noise
        #
        #             vf_each = 1.0 - F.cosine_similarity(delta_tgt, delta_noise, dim=-1)
        #             vf_each = vf_each.clamp(0.0, 2.0)
        #
        #             beta = float(getattr(self, "vf_layer_beta", 1.0))
        #             max_w = float(getattr(self, "vf_layer_max_w", 50.0))
        #             w = alpha_weight(lid, L=n_layers, beta=beta, max_w=max_w).to(vf_each.dtype)
        #
        #             vf_loss = (w * vf_each).sum() / w.sum().clamp_min(1e-9)
        #             loss = loss + float(getattr(self, "vf_layer_alpha", 0.0)) * vf_loss

        ## logits soft flow
        # if float(getattr(self, "vf_layer_alpha", 0.0)) > 0.0 and getattr(self, "vf_net", None) is not None:
        #     if self.coarse_head is None:
        #         return (loss, outputs) if return_outputs else loss
        #
        #     layer_bucket = layer_bucket_logits_from_hidden_states(
        #         coarse_head=self.coarse_head,
        #         hidden_states=list(hidden_states),
        #         pred_pos=pred_pos,
        #         teacher_topk_ids=teacher_topk_ids,
        #     )
        #
        #     n_layers = layer_bucket.shape[2]
        #     D = layer_bucket.shape[3]  # K+1
        #
        #     if n_layers >= 2:
        #         valid_bs = valid.reshape(-1)  # [B*S]
        #         Nv_steps = int(valid_bs.sum().item())
        #
        #         if Nv_steps > 0:
        #             x_i_all = layer_bucket[:, :, : n_layers - 1, :]  # [B,S,n_layers-1,D]
        #             x_i = x_i_all.reshape(B * S, n_layers - 1, D)[valid_bs]  # [Nv,n_layers-1,D]
        #
        #             # teacher soft logits for each valid generated step: [Nv, D]
        #             t_soft = teacher_bucket_logits.reshape(B * S, D)[valid_bs]
        #
        #             Hdim = hidden_states[1].shape[-1]
        #             seqL = hidden_states[1].shape[1]
        #             pos = pred_pos.clamp(min=0, max=seqL - 1)  # [B,S]
        #             pflat = pos.reshape(-1)  # [B*S]
        #             bflat = torch.arange(B, device=device)[:, None].expand(B, S).reshape(-1)
        #
        #             hs_per_layer = []
        #             for li in range(n_layers):
        #                 hs_per_layer.append(hidden_states[li + 1][bflat, pflat])
        #
        #             hs = torch.stack(hs_per_layer, dim=1)  # [B*S,n_layers,H]
        #             hs_i = hs[:, : n_layers - 1, :][valid_bs]  # [Nv,n_layers-1,H]
        #
        #             layer_ids = torch.arange(n_layers - 1, device=device, dtype=torch.long)
        #             layer_ids = layer_ids.unsqueeze(0).expand(hs_i.shape[0], n_layers - 1)  # [Nv,n_layers-1]
        #
        #             layer_emb = (layer_ids.float() / float(max(1, n_layers))).unsqueeze(-1)
        #
        #             Nv = hs_i.shape[0]
        #             M = Nv * (n_layers - 1)
        #
        #             x_in = x_i.reshape(M, D)
        #             x_teacher = t_soft.unsqueeze(1).expand(Nv, n_layers - 1, D).reshape(M, D).detach()
        #             c_in = hs_i.reshape(M, Hdim)
        #             e_in = layer_emb.reshape(M, 1)
        #             lid = layer_ids.reshape(M)
        #
        #             dev = x_in.device
        #             try:
        #                 vf_dtype = next(self.vf_net.parameters()).dtype
        #             except StopIteration:
        #                 vf_dtype = x_in.dtype
        #             self.vf_net = self.vf_net.to(device=dev, dtype=vf_dtype)
        #
        #             x_pred = vf_predict_next_layer_logits(
        #                 self.vf_net,
        #                 x_layer=x_in,
        #                 layer_id=lid,
        #                 history_c=c_in,
        #                 layer_emb=e_in,
        #                 n_layers=n_layers,
        #                 n_euler=int(getattr(self, "vf_layer_n_euler", 1)),
        #             ).float()
        #
        #             # ===== teacher soft distribution as flow target =====
        #             # target direction: current layer -> teacher soft endpoint
        #             delta_tgt = x_teacher - x_in  # [M, D]
        #             delta_pred = x_pred - x_in    # [M, D]
        #
        #             vf_each = 1.0 - F.cosine_similarity(delta_tgt, delta_pred, dim=-1)
        #             vf_each = vf_each.clamp(0.0, 2.0)
        #
        #             # Optional: if you want stronger endpoint matching, replace the two lines above with:
        #             # tau = max(1e-6, float(getattr(self, "vf_layer_tau", 1.0)))
        #             # vf_each = _kl_logits((x_teacher / tau), (x_pred / tau)).float() * (tau ** 2)
        #
        #             beta = float(getattr(self, "vf_layer_beta", 1.0))
        #             max_w = float(getattr(self, "vf_layer_max_w", 50.0))
        #             w = alpha_weight(lid, L=n_layers, beta=beta, max_w=max_w).to(vf_each.dtype)
        #
        #             vf_loss = (w * vf_each).sum() / w.sum().clamp_min(1e-9)
        #             loss = loss + float(getattr(self, "vf_layer_alpha", 0.0)) * vf_loss

        return (loss, outputs) if return_outputs else loss

def _topk_hard_targets_from_labels(
    labels: torch.Tensor,           # [B, L]
    pred_pos: torch.Tensor,         # [B, S]
    teacher_topk_ids: torch.Tensor, # [B, S, K]
):
    """
    返回:
      topk_target: [B,S]，只有命中 top-k 时才有意义
      in_topk:     [B,S] bool，gold 是否在 teacher top-k 中
    """
    L = labels.shape[1]
    tgt_pos = (pred_pos + 1).clamp(min=0, max=L - 1)   # [B,S]
    gold_ids = labels.gather(1, tgt_pos)               # [B,S]

    safe_topk = teacher_topk_ids.clamp_min(0)          # [B,S,K]
    match = safe_topk.eq(gold_ids.unsqueeze(-1))       # [B,S,K]
    in_topk = match.any(dim=-1)                        # [B,S]
    topk_target = match.float().argmax(dim=-1).long()  # [B,S]

    return topk_target, in_topk






"""Soft KD (top-k + 'others' bucket) for autoregressive LMs.

Expected jsonl format per line:
{
  "prompt": "...",
  "rollout": [
    {
      "step": 0,
      "topk": {
        "token_ids": [...K...],
        "logits": [...K...],
        "others_logit": float,
        "bucket_logits": [...K+1...]   # optional; if absent, we will build it
      },
      "chosen": {"token_id": int, ...}
    },
    ...
  ]
}

This module provides:
- load_jsonl_prompt_rollout
- build_softkd_example
- build_softkd_train_val_from_stage_jsonl
- SoftKDCollator
- SoftKDTrainer

You can plug these into your existing training script.
"""

# from __future__ import annotations
#
# import json
# from dataclasses import dataclass
# from typing import Any, Dict, List, Optional, Sequence, Tuple
#
# import torch
# import torch.nn.functional as F
# from torch.utils.data import Dataset
#
# try:
#     from transformers import Trainer
# except Exception:  # pragma: no cover
#     Trainer = object  # type: ignore
#
#
# def load_jsonl_prompt_rollout(path: str, limit: int = -1) -> List[Dict[str, Any]]:
#     """Load jsonl where each line contains at least `prompt` and `rollout`."""
#     items: List[Dict[str, Any]] = []
#     with open(path, "r", encoding="utf-8") as f:
#         for i, line in enumerate(f):
#             if limit > 0 and i >= limit:
#                 break
#             line = line.strip()
#             if not line:
#                 continue
#             items.append(json.loads(line))
#     return items
#
#
# def _extract_rollout_teacher_info(
#     ex: Dict[str, Any],
#     rollout_key: str = "rollout",
#     topk_key: str = "topk",
#     chosen_key: str = "chosen",
# ) -> Tuple[List[int], List[List[int]], List[List[float]]]:
#     """Return (chosen_ids, topk_ids_per_step, bucket_logits_per_step)."""
#     rollout = ex[rollout_key]
#     chosen_ids: List[int] = []
#     topk_ids: List[List[int]] = []
#     bucket_logits: List[List[float]] = []
#
#     for step_info in rollout:
#         chosen_ids.append(int(step_info[chosen_key]["token_id"]))
#         tk = step_info[topk_key]
#         tk_ids = [int(x) for x in tk["token_ids"]]
#         topk_ids.append(tk_ids)
#
#         if "bucket_logits" in tk and tk["bucket_logits"] is not None:
#             bl = [float(x) for x in tk["bucket_logits"]]
#         else:
#             # Build [topk_logits..., others_logit]
#             bl = [float(x) for x in tk["logits"]] + [float(tk["others_logit"])]
#         bucket_logits.append(bl)
#
#     return chosen_ids, topk_ids, bucket_logits
#
#
# def build_softkd_example(
#     ex: Dict[str, Any],
#     tokenizer,
#     max_len: int,
#     prefix: str = "",
#     suffix: str = "",
#     prompt_key: str = "prompt",
#     rollout_key: str = "rollout",
# ) -> Dict[str, Any]:
#     """Create one training sample:
#
#     - input is (prefix + prompt + suffix)
#     - labels are only the rollout chosen tokens (teacher-chosen sequence)
#     - teacher_topk_ids / teacher_bucket_logits are aligned per generated step
#
#     Note: we assume teacher and student share the same tokenizer / vocab.
#     """
#     prompt = ex[prompt_key]
#     chosen_ids, topk_ids, bucket_logits = _extract_rollout_teacher_info(ex, rollout_key=rollout_key)
#
#     # Prompt tokens
#     p_ids = tokenizer.encode(prefix + prompt + suffix, add_special_tokens=False)
#
#     # Truncate if needed. Ensure room for at least 1 generated token.
#     max_prompt = max(1, max_len - len(chosen_ids) - 1)
#     if len(p_ids) > max_prompt:
#         p_ids = p_ids[-max_prompt:]
#
#     # If the generated part itself is longer than the remaining budget, keep only the prefix steps.
#     max_gen = max(0, max_len - len(p_ids))
#     if max_gen < len(chosen_ids):
#         chosen_ids = chosen_ids[:max_gen]
#         topk_ids = topk_ids[:max_gen]
#         bucket_logits = bucket_logits[:max_gen]
#
#     input_ids = p_ids + chosen_ids
#
#     # Labels: mask prompt part with -100, supervise on generated part
#     labels = [-100] * len(p_ids) + chosen_ids
#
#     attention_mask = [1] * len(input_ids)
#
#     return {
#         "input_ids": input_ids,
#         "attention_mask": attention_mask,
#         "labels": labels,
#         "teacher_topk_ids": topk_ids,          # List[S][K]
#         "teacher_bucket_logits": bucket_logits # List[S][K+1]
#     }
#
#
# class _SoftKDDataset(Dataset):
#     def __init__(self, items: Sequence[Dict[str, Any]]):
#         self.items = list(items)
#
#     def __len__(self) -> int:
#         return len(self.items)
#
#     def __getitem__(self, idx: int) -> Dict[str, Any]:
#         return self.items[idx]
#
#
# def build_softkd_train_val_from_stage_jsonl(
#     jsonl_path: str,
#     tokenizer,
#     max_len: int,
#     prefix: str = "",
#     suffix: str = "",
#     val_ratio: float = 0.01,
#     limit: int = -1,
#     seed: int = 42,
#     prompt_key: str = "prompt",
#     rollout_key: str = "rollout",
# ) -> Tuple[Dataset, Dataset]:
#     items = load_jsonl_prompt_rollout(jsonl_path, limit=limit)
#
#     # Build examples
#     built: List[Dict[str, Any]] = []
#     for ex in items:
#         if rollout_key not in ex or not ex[rollout_key]:
#             continue
#         built.append(
#             build_softkd_example(
#                 ex,
#                 tokenizer=tokenizer,
#                 max_len=max_len,
#                 prefix=prefix,
#                 suffix=suffix,
#                 prompt_key=prompt_key,
#                 rollout_key=rollout_key,
#             )
#         )
#
#     # Split train/val
#     g = torch.Generator().manual_seed(seed)
#     perm = torch.randperm(len(built), generator=g).tolist()
#     built = [built[i] for i in perm]
#
#     n_val = max(1, int(len(built) * val_ratio)) if len(built) > 1 else 0
#     val_items = built[:n_val]
#     train_items = built[n_val:]
#
#     return _SoftKDDataset(train_items), _SoftKDDataset(val_items)
#
#
# @dataclass
# class SoftKDCollator:
#     """Pad variable-length input + teacher TopK tensors.
#
#     Produces:
#       input_ids: (B, L)
#       attention_mask: (B, L)
#       labels: (B, L)
#       teacher_topk_ids: (B, S, K)
#       teacher_bucket_logits: (B, S, K+1)
#
#     Padding values:
#       input_ids: pad_token_id
#       labels: -100
#       teacher_topk_ids: -1
#       teacher_bucket_logits: -1e9 (so softmax ~0)
#     """
#
#     pad_token_id: int
#
#     def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
#         bs = len(features)
#         max_L = max(len(x["input_ids"]) for x in features)
#         max_S = max(len(x["teacher_topk_ids"]) for x in features)
#         K = len(features[0]["teacher_topk_ids"][0])
#
#         input_ids = torch.full((bs, max_L), self.pad_token_id, dtype=torch.long)
#         attn = torch.zeros((bs, max_L), dtype=torch.long)
#         labels = torch.full((bs, max_L), -100, dtype=torch.long)
#
#         teacher_topk_ids = torch.full((bs, max_S, K), -1, dtype=torch.long)
#         teacher_bucket_logits = torch.full((bs, max_S, K + 1), -1e9, dtype=torch.float32)
#
#         for i, x in enumerate(features):
#             L = len(x["input_ids"])
#             S = len(x["teacher_topk_ids"])
#
#             input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
#             attn[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
#             labels[i, :L] = torch.tensor(x["labels"], dtype=torch.long)
#
#             teacher_topk_ids[i, :S, :K] = torch.tensor(x["teacher_topk_ids"], dtype=torch.long)
#             teacher_bucket_logits[i, :S, :K + 1] = torch.tensor(x["teacher_bucket_logits"], dtype=torch.float32)
#
#         return {
#             "input_ids": input_ids,
#             "attention_mask": attn,
#             "labels": labels,
#             "teacher_topk_ids": teacher_topk_ids,
#             "teacher_bucket_logits": teacher_bucket_logits,
#         }
#
#
# class SoftKDTrainer(Trainer):
#     """Trainer that adds per-token KL(teacher||student) on a bucketed (TopK+others) distribution."""
#
#     def __init__(
#         self,
#         *args,
#         kd_temperature: float = 1.0,
#         kd_alpha: float = 1.0,
#         **kwargs,
#     ):
#         super().__init__(*args, **kwargs)
#         self.kd_temperature = float(kd_temperature)
#         self.kd_alpha = float(kd_alpha)
#
#     @staticmethod
#     def _student_bucket_logits(
#         logits: torch.Tensor,          # (B, L, V)
#         positions: torch.Tensor,       # (B, S)
#         topk_ids: torch.Tensor,        # (B, S, K)
#     ) -> torch.Tensor:
#         """Compute student bucket logits (B,S,K+1) aligned to teacher topk ids.
#
#         Others bucket logit is computed exactly from logsumexp:
#             others = logsumexp(all) + log(1 - sum(exp(topk - logsumexp(all))))
#         """
#         B, L, V = logits.shape
#         B2, S = positions.shape
#         assert B == B2
#
#         device = logits.device
#
#         # logsumexp over vocab for all positions
#         lse_all = torch.logsumexp(logits, dim=-1)  # (B, L)
#         pos = positions.clamp(0, L - 1)
#         lse = lse_all.gather(1, pos)               # (B, S)
#
#         # Gather topk logits
#         B_idx = torch.arange(B, device=device)[:, None, None]
#         S_idx = pos[:, :, None]
#
#         safe_topk = topk_ids.clamp(min=0)
#         topk_logits = logits[B_idx, S_idx, safe_topk]  # (B, S, K)
#
#         # ratio = sum exp(topk - lse) = prob mass of topk under student
#         ratio = torch.exp(topk_logits - lse[:, :, None]).sum(dim=-1)  # (B, S)
#         ratio = ratio.clamp(min=0.0, max=1.0 - 1e-6)
#         others = lse + torch.log1p(-ratio)  # (B, S)
#
#         return torch.cat([topk_logits, others[:, :, None]], dim=-1)
#
#     def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
#         """Compute loss for SoftKD.
#
#         Notes on alignment:
#         - For causal LM, logits at position t predict the token at position t+1.
#         - Therefore, for a target token located at absolute index j in `labels`,
#           the corresponding prediction logits are at index j-1.
#         """
#         # ---- pop teacher fields (not consumed by model.forward) ----
#         teacher_topk_ids = inputs.pop("teacher_topk_ids")          # [B, S, K]
#         teacher_bucket_logits = inputs.pop("teacher_bucket_logits")# [B, S, K+1] (last = others bucket)
#         labels = inputs.pop("labels")                              # [B, L]
#
#         # ---- CE loss (use model's built-in shifting to match standard Trainer) ----
#         outputs = model(**inputs, labels=labels)
#         ce_loss = outputs.loss
#         logits = outputs.logits  # [B, L, V]
#
#         # If alpha==0, behave exactly like standard SFT
#         alpha = float(getattr(self, "kd_alpha", 0.0))
#         if alpha <= 0.0:
#             loss = ce_loss
#             return (loss, outputs) if return_outputs else loss
#
#         # ---- build masks / positions for KD ----
#         B, L = labels.shape
#         device = labels.device
#
#         # where target tokens live (prompt part is -100)
#         label_mask = labels.ne(-100)          # [B, L]
#         num_gen = label_mask.long().sum(dim=1)  # [B]
#         has_gen = num_gen.gt(0)
#
#         # index of first generated token in the full sequence (absolute label index)
#         # (if no generated token, argmax -> 0, but we gate with has_gen)
#         label_start = label_mask.float().argmax(dim=1)  # [B]
#
#         # teacher steps
#         B2, S, K = teacher_topk_ids.shape
#         assert B2 == B, "teacher_topk_ids batch mismatch"
#
#         step_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, S)  # [B, S]
#
#         # prediction positions in logits for each step (off-by-one fix!)
#         # step 0 predicts token at label_start, using logits at label_start-1
#         pred_pos = (label_start.unsqueeze(1) - 1) + step_ids  # [B, S]
#
#         # valid steps: within generated length, within sequence bounds, and teacher step not padded
#         within_gen = step_ids.lt(num_gen.unsqueeze(1))                         # [B, S]
#         within_seq = pred_pos.ge(0) & pred_pos.lt(L)                           # [B, S]
#         teacher_step_mask = teacher_topk_ids[..., 0].ne(-1)                  # [B, S]
#         valid = within_gen & within_seq & teacher_step_mask & has_gen.unsqueeze(1)  # [B, S]
#
#         denom = valid.float().sum().clamp_min(1.0)
#
#         # ---- KD loss over K+1 buckets (top-k + others) ----
#         # student bucket logits: [B, S, K+1]
#         student_bucket_logits = self._student_bucket_logits(
#             logits=logits, topk_ids=teacher_topk_ids, positions=pred_pos
#         )
#
#         # temperature scaling
#         T = float(getattr(self, "kd_temperature", 1.0))
#         student_log_probs = F.log_softmax(student_bucket_logits / T, dim=-1)   # [B, S, K+1]
#         teacher_probs = F.softmax(teacher_bucket_logits / T, dim=-1)           # [B, S, K+1]
#
#         # KL(teacher || student)
#         kd_per_step = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)  # [B, S]
#         kd_loss = (kd_per_step * valid.float()).sum() / denom
#         kd_loss = kd_loss * (T ** 2)
#
#         # ---- final ----
#         loss = (1.0 - alpha) * ce_loss + alpha * kd_loss
#         return (loss, outputs) if return_outputs else loss
#
#
#
# # ==== VF LAYER-TRANSITION EXTENSION (auto-added) ====
# # 目的：使用“冻结的最外层输出 MLP/Head”作为 probe，在每一层计算粗粒度 bucket logits，
# # 再用已经训练好的 VFNet 预测下一层 bucket logits 的趋势，并与真实下一层 bucket logits 做 loss。
# #
# # 你描述的流程：
# #   1) 从 student 模型抽出 output head（lm_head / output_embeddings），deepcopy 后冻结，作为 coarse_head
# #   2) forward 时拿到每层 hidden_states，在需要的位置（pred_pos）用 coarse_head 产生每层 bucket logits
# #   3) 用 (x_layer, history_c=hidden, layer_emb, layer_id, t) 走 VFNet，积分到下一层 time，得到 x_{layer+1}^pred
# #   4) 与真实下一层 bucket logits（同样由 coarse_head 从下一层 hidden 得到）做 KL loss
# #
# # 注意：这部分会对每层做一次 head(hidden)->vocab logits（计算 others 桶需要 full vocab），算力开销会比较大。
# #      你可以先把 vf_layer_alpha 设小一点验证可跑，再优化（比如近似 others 或提前缓存）。
# import copy
#
# def make_frozen_coarse_head(model: torch.nn.Module) -> torch.nn.Module:
#     """把最外层输出 head deepcopy 出来并冻结，用来做每层的粗粒度 logits probe。"""
#     head = None
#     if hasattr(model, "lm_head") and model.lm_head is not None:
#         head = model.lm_head
#     else:
#         try:
#             head = model.get_output_embeddings()
#         except Exception:
#             head = None
#     if head is None:
#         raise RuntimeError("Cannot find output head (lm_head or get_output_embeddings).")
#     coarse = copy.deepcopy(head).eval()
#     for p in coarse.parameters():
#         p.requires_grad_(False)
#     return coarse
#
# def _bucket_logits_from_full(
#     full_logits: torch.Tensor,   # [N, V]
#     topk_ids: torch.Tensor,      # [N, K]
# ) -> torch.Tensor:
#     """把 full vocab logits 压成 K+1 bucket logits（TopK + Others logsumexp）。"""
#     topk = full_logits.gather(-1, topk_ids)  # [N, K]
#     mask = torch.zeros_like(full_logits, dtype=torch.bool)
#     mask.scatter_(1, topk_ids, True)
#     others = torch.logsumexp(full_logits.masked_fill(mask, float("-inf")), dim=-1)  # [N]
#     return torch.cat([topk, others[:, None]], dim=-1)  # [N, K+1]
#
# def layer_bucket_logits_from_hidden_states(
#     coarse_head: torch.nn.Module,
#     hidden_states: List[torch.Tensor],  # len = n_layers+1, each [B, L, H]
#     pred_pos: torch.Tensor,             # [B, S]
#     teacher_topk_ids: torch.Tensor,     # [B, S, K] (可能含 -1 padding)
# ) -> torch.Tensor:
#     """计算每层在 pred_pos 的 bucket logits（TopK+others），输出 [B, S, n_layers, K+1]。"""
#
#     device = pred_pos.device
#     B, S = pred_pos.shape
#     K = teacher_topk_ids.shape[-1]
#     n_layers = len(hidden_states) - 1
#
#     # seq len
#     L = hidden_states[1].shape[1]
#
#     # ---- 1) pred_pos 防越界：clamp 到 [0, L-1] ----
#     pos = pred_pos.clamp(min=0, max=L - 1)
#
#     batch_idx = torch.arange(B, device=device)[:, None].expand(B, S)  # [B,S]
#     bflat = batch_idx.reshape(-1)  # [B*S]
#     pflat = pos.reshape(-1)        # [B*S]
#
#     # ---- 2) topk ids 防越界：先把 -1 pad 改成 0；后面再按 V clamp_max ----
#     topk_flat = teacher_topk_ids.reshape(-1, K)
#     topk_flat = topk_flat.clamp_min(0)  # 把 -1 变成 0（后面 loss 会 mask 掉这些无效步）
#
#     buckets_per_layer = []
#     for i in range(n_layers):
#         h = hidden_states[i + 1]        # [B,L,H]
#         h_sel = h[bflat, pflat]         # [B*S, H]
#
#         # coarse_head 对齐 device/dtype（coarse_head 是 copy 冻结，不影响原模型）
#         coarse_head = coarse_head.to(device=h_sel.device, dtype=h_sel.dtype)
#
#         full = coarse_head(h_sel)       # [B*S, V]
#         V = full.shape[-1]
#
#         # 再按 V clamp_max，避免 teacher_topk_ids 里有奇怪的大 id（极少但保险）
#         safe_topk = topk_flat.clamp_max(V - 1)
#
#         bucket = _bucket_logits_from_full(full.float(), safe_topk)  # [B*S, K+1]
#         buckets_per_layer.append(bucket)
#
#     out = torch.stack(buckets_per_layer, dim=0).permute(1, 0, 2)  # [B*S, n_layers, K+1]
#     return out.reshape(B, S, n_layers, K + 1).to(device=device)
#
# def vf_predict_next_layer_logits(
#     vf_net: torch.nn.Module,
#     x_layer: torch.Tensor,     # [N, D]
#     layer_id: torch.Tensor,    # [N] long
#     history_c: torch.Tensor,   # [N, c_dim]
#     layer_emb: torch.Tensor,   # [N, emb_dim]
#     n_layers: int,
#     n_euler: int = 1,
#     eps_t: float = 1e-5,
# ) -> torch.Tensor:
#     """用 VFNet 从 layer_id 的 time 积分到下一层 time，预测 x_{layer+1}。"""
#     device = x_layer.device
#     model_dtype = next(vf_net.parameters()).dtype
#     x = x_layer.to(dtype=model_dtype)
#     c = history_c.to(dtype=model_dtype)
#     e = layer_emb.to(dtype=model_dtype)
#     lid = layer_id.to(device=device, dtype=torch.long)
#
#     t0 = (lid.float() / float(n_layers)).clamp(0.0, 1.0 - eps_t)  # [N]
#     t1 = ((lid.float() + 1.0) / float(n_layers)).clamp(0.0, 1.0 - eps_t)
#     dt = ((t1 - t0) / float(max(1, n_euler))).to(torch.float32)   # [N]
#     t = t0.to(torch.float32)
#
#     for _ in range(max(1, n_euler)):
#         t_in = t.to(dtype=model_dtype)
#         v = vf_net(x, t_in, lid, c, e)  # [N,D]
#         x = x + dt.to(dtype=model_dtype)[:, None] * v
#         t = (t + dt).clamp(0.0, 1.0 - eps_t)
#
#     return x  # [N,D]
#
# def _kl_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
#     """KL(softmax(p)||softmax(q))，返回 [N]"""
#     logp = F.log_softmax(p_logits, dim=-1)
#     p = logp.exp()
#     logq = F.log_softmax(q_logits, dim=-1)
#     return torch.sum(p * (logp - logq), dim=-1)
#
# class VFTransitionTrainer(SoftKDTrainer):
#     """SoftKD + VF 预测下一层 bucket logits 的 transition loss"""
#
#     def __init__(
#         self,
#         *args,
#         vf_net=None,
#         vf_ckpt_path: Optional[str] = None,
#         coarse_head: Optional[torch.nn.Module] = None,
#         vf_layer_alpha: float = 1.0,
#         vf_layer_n_euler: int = 1,
#         vf_layer_tau: float = 1.0,
#         **kwargs,
#     ):
#         super().__init__(*args, **kwargs)
#         self.vf_layer_alpha = float(vf_layer_alpha)
#         self.vf_layer_n_euler = int(vf_layer_n_euler)
#         self.vf_layer_tau = float(vf_layer_tau)
#         self.coarse_head = coarse_head
#         if vf_net is None and vf_ckpt_path is not None:
#             from utils.vf_loader import load_frozen_vf  # type: ignore
#             self.vf_net, _ = load_frozen_vf(vf_ckpt_path, device="cpu", dtype=torch.float32)
#         else:
#             self.vf_net = vf_net
#
#         self.coarse_head = coarse_head
#
#     def alpha_weight(self,layer_id: torch.Tensor, L: int, beta: float, max_w: float = 50.0) -> torch.Tensor:
#         num = (layer_id.float() + 1.0)
#         den = (L - (layer_id.float() + 1.0)).clamp_min(1.0)
#         w = (num / den).pow(beta)
#         return w.clamp_max(max_w)
#
#     def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
#         teacher_topk_ids = inputs.pop("teacher_topk_ids")            # [B,S,K]
#         teacher_bucket_logits = inputs.pop("teacher_bucket_logits")  # [B,S,K+1]
#         labels = inputs.pop("labels")                                # [B,L]
#
#         outputs = model(**inputs, labels=labels, output_hidden_states=True, return_dict=True)
#         ce_loss = outputs.loss
#         logits = outputs.logits
#         hidden_states = list(outputs.hidden_states)
#
#         # --- SoftKD ---
#         alpha = float(getattr(self, "kd_alpha", 0.0))
#         if alpha <= 0.0:
#             loss = ce_loss
#             return (loss, outputs) if return_outputs else loss
#
#         device = logits.device
#         B, L, _ = logits.shape
#         _, S, K = teacher_topk_ids.shape
#
#         labels_mask = labels.ne(-100)
#         has_gen = labels_mask.any(dim=1)
#         label_start = torch.where(
#             has_gen,
#             labels_mask.float().argmax(dim=1),
#             torch.zeros_like(has_gen, dtype=torch.long),
#         )
#         num_gen = labels_mask.long().sum(dim=1)
#         step_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, S)
#         pred_pos = (label_start.unsqueeze(1) - 1) + step_ids  # [B,S]
#
#         within_gen = step_ids.lt(num_gen.unsqueeze(1))
#         within_seq = pred_pos.ge(0) & pred_pos.lt(L)
#         teacher_step_mask = teacher_topk_ids[..., 0].ne(-1)
#         valid = within_gen & within_seq & teacher_step_mask & has_gen.unsqueeze(1)
#         denom = valid.float().sum().clamp_min(1.0)
#
#         student_bucket_logits = self._student_bucket_logits(logits=logits, topk_ids=teacher_topk_ids, positions=pred_pos)
#
#         T_kd = float(getattr(self, "kd_temperature", 1.0))
#
#         # 只对 valid step 计算 KL，避免 NaN*0 传播
#         valid_idx = valid.nonzero(as_tuple=True)  # (b_idx, s_idx)
#         if valid_idx[0].numel() == 0:
#             kd_loss = logits.new_zeros(())
#         else:
#             s_sel = student_bucket_logits[valid_idx]  # [N_valid, D]
#             t_sel = teacher_bucket_logits[valid_idx]  # [N_valid, D]
#
#             s_logp = F.log_softmax(s_sel / T_kd, dim=-1)
#             t_p = F.softmax(t_sel / T_kd, dim=-1)
#
#             # 可选：如果 teacher 数据里偶尔有 inf/nan，直接清理一下更稳
#             t_p = torch.nan_to_num(t_p, nan=0.0, posinf=0.0, neginf=0.0)
#             s_logp = torch.nan_to_num(s_logp, nan=0.0, posinf=0.0, neginf=0.0)
#
#             kd = F.kl_div(s_logp, t_p, reduction="batchmean") * (T_kd ** 2)
#             kd_loss = kd
#
#         loss = (1.0 - alpha) * ce_loss + alpha * kd_loss
#
#         # --- VF layer-transition loss ---
#         if self.vf_layer_alpha > 0.0 and self.vf_net is not None:
#
#             layer_bucket = layer_bucket_logits_from_hidden_states(
#                 coarse_head=self.coarse_head,
#                 hidden_states=hidden_states,
#                 pred_pos=pred_pos,
#                 teacher_topk_ids=teacher_topk_ids,
#             )  # [B,S,n_layers,D]
#
#             n_layers = layer_bucket.shape[2]
#             D = layer_bucket.shape[3]
#             if n_layers >= 2:
#                 valid_bs = valid.reshape(-1)  # [B*S]
#                 if int(valid_bs.sum().item()) > 0:
#                     # x_i and target x_{i+1}
#                     x_i = layer_bucket[:, :, : n_layers - 1, :].reshape(B * S, n_layers - 1, D)[valid_bs]
#                     x_tgt = layer_bucket[:, :, 1:, :].reshape(B * S, n_layers - 1, D)[valid_bs]
#
#                     # history_c: 用 hidden state 本身（c_dim=hidden_size，与 trainVF 一致）
#                     H = hidden_states[1].shape[-1]
#                     L = hidden_states[1].shape[1]
#                     pos = pred_pos.clamp(min=0, max=L - 1)
#                     pidx = pos.reshape(-1)
#                     bidx = torch.arange(B, device=device)[:, None].expand(B, S).reshape(-1)
#                     hs_layers = []
#                     for i in range(n_layers):
#                         hs_layers.append(hidden_states[i + 1][bidx, pidx])  # [B*S,H]
#                     hs = torch.stack(hs_layers, dim=1)  # [B*S,n_layers,H]
#                     hs_i = hs[:, : n_layers - 1, :][valid_bs]  # [Nv,n_layers-1,H]
#
#                     layer_ids = torch.arange(n_layers - 1, device=device, dtype=torch.long)[None, :].expand(hs_i.shape[0], -1)
#                     layer_emb = (layer_ids.float() / float(max(1, n_layers))).unsqueeze(-1)  # [Nv,n_layers-1,1]
#
#                     Nv = hs_i.shape[0]
#                     x_in = x_i.reshape(Nv * (n_layers - 1), D)
#                     x_gt = x_tgt.reshape(Nv * (n_layers - 1), D)
#                     c_in = hs_i.reshape(Nv * (n_layers - 1), H)
#                     e_in = layer_emb.reshape(Nv * (n_layers - 1), 1)
#                     lid = layer_ids.reshape(Nv * (n_layers - 1))
#
#                     dev = x_in.device
#                     try:
#                         vf_dtype = next(self.vf_net.parameters()).dtype
#                     except StopIteration:
#                         vf_dtype = x_in.dtype
#                     self.vf_net = self.vf_net.to(device=dev, dtype=vf_dtype)
#
#                     x_pred = vf_predict_next_layer_logits(
#                         self.vf_net,
#                         x_layer=x_in,
#                         layer_id=lid,
#                         history_c=c_in,
#                         layer_emb=e_in,
#                         n_layers=n_layers,
#                         n_euler=self.vf_layer_n_euler,
#                     ).float()
#
#                     tau = max(1e-6, float(self.vf_layer_tau))
#                     vf_each = _kl_logits((x_gt / tau), (x_pred / tau)).float()  # [M]
#
#                     # ✅ 越靠后层越大：参考 trainVF 的 alpha_weight
#                     beta = float(getattr(self, "vf_layer_beta", 1.0))  # 你可以在 args/config 里加
#                     max_w = float(getattr(self, "vf_layer_max_w", 50.0))  # 同 trainVF 默认 50
#
#                     # lid 是 0..n_layers-2（对应 transition i->i+1）
#                     # L 用 n_layers（或 n_layers-1 都行；想更“爆炸”就用 n_layers-1）
#                     a = alpha_weight(lid, L=n_layers, beta=beta, max_w=max_w).to(vf_each.dtype)  # [M]
#
#                     vf_loss = (a * vf_each).sum() / a.sum().clamp_min(1e-9)
#                     vf_loss = vf_loss * (tau ** 2)
#
#                     loss = loss + self.vf_layer_alpha * vf_loss
#
#         return (loss, outputs) if return_outputs else loss

# ==== VF LAYER-TRANSITION EXTENSION END ====
