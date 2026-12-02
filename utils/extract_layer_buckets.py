# extract_small_layer_bucket_logits_v5_fix.py
# -*- coding: utf-8 -*-

import argparse
import json
import os
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm.auto import tqdm


def get_transformer_layers(model) -> torch.nn.ModuleList:
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        return m.model.layers
    if hasattr(m, "transformer") and hasattr(m.transformer, "h"):
        return m.transformer.h
    raise RuntimeError("Cannot locate transformer layers. Please adapt get_transformer_layers().")


def get_lm_head_and_final_norm(model):
    m = model.get_base_model() if hasattr(model, "get_base_model") else model

    lm_head = None
    if hasattr(m, "get_output_embeddings"):
        lm_head = m.get_output_embeddings()
    if lm_head is None:
        lm_head = getattr(m, "lm_head", None)
    if lm_head is None:
        raise RuntimeError("Cannot find lm_head / output embeddings")

    final_norm = None
    if hasattr(m, "model"):
        final_norm = getattr(m.model, "norm", None) or getattr(m.model, "final_layernorm", None)
    if final_norm is None and hasattr(m, "transformer"):
        final_norm = getattr(m.transformer, "ln_f", None)

    return lm_head, final_norm


def make_position_ids(attn: torch.Tensor) -> torch.Tensor:
    pos = attn.long().cumsum(-1) - 1
    pos = pos.masked_fill(attn == 0, 0)
    return pos


def make_sinusoidal_layer_emb(
    n_layers: int,
    dim: int,
    *,
    normalize_pos: bool = False,
    device: str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """
    Deterministic sinusoidal layer-id embedding.
    return: [n_layers, dim]
    """
    if dim <= 0:
        raise ValueError("dim must be > 0")

    pos = torch.arange(n_layers, device=device, dtype=torch.float32)  # [n_layers]
    if normalize_pos:
        denom = max(1, n_layers - 1)
        pos = pos / float(denom)

    half = dim // 2
    emb = torch.zeros((n_layers, dim), device=device, dtype=torch.float32)

    if half > 0:
        inv_freq = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / float(half)
        )  # [half]
        angles = pos[:, None] * inv_freq[None, :]  # [n_layers, half]
        emb[:, 0 : 2 * half : 2] = torch.sin(angles)
        emb[:, 1 : 2 * half : 2] = torch.cos(angles)

    if dim % 2 == 1:
        emb[:, -1] = pos

    return emb.to(dtype=dtype)


class LayerLastHiddenCatcher:
    """
    forward hooks 捕获每个 transformer block 的输出 hidden，并只保留“最后有效位置”的 [B,H]。
    stack() -> [n_layers, B, H]
    """
    def __init__(self, layers: torch.nn.ModuleList):
        self.layers = layers
        self.handles = []
        self.last_pos: Optional[torch.Tensor] = None  # [B] or None
        self._buf: List[Optional[torch.Tensor]] = [None] * len(layers)

        for idx, layer in enumerate(layers):
            h = layer.register_forward_hook(self._make_hook(idx))
            self.handles.append(h)

    def _make_hook(self, idx: int):
        def hook(_module, _inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out  # [B,L,H] or [B,1,H]
            if not torch.is_tensor(h) or h.dim() != 3:
                raise RuntimeError(f"Unexpected hidden output type/dim: {type(h)} {getattr(h, 'shape', None)}")

            if h.size(1) == 1:
                last = h[:, 0, :]  # [B,H]
            else:
                if self.last_pos is None:
                    raise RuntimeError("last_pos is None but sequence_len > 1")
                B = h.size(0)
                ar = torch.arange(B, device=h.device)
                last = h[ar, self.last_pos, :]  # [B,H]
            self._buf[idx] = last
        return hook

    def begin(self, last_pos: Optional[torch.Tensor]):
        self.last_pos = last_pos
        for i in range(len(self._buf)):
            self._buf[i] = None

    def stack(self) -> torch.Tensor:
        if any(x is None for x in self._buf):
            miss = [i for i, x in enumerate(self._buf) if x is None]
            raise RuntimeError(f"Some layer outputs not captured: {miss}")
        return torch.stack([x for x in self._buf if x is not None], dim=0)

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def layer_other_logit_chunked(
    H_layers: torch.Tensor,     # [n_layers,B,H]
    W: torch.Tensor,            # [V,H]
    b: Optional[torch.Tensor],  # [V] or None
    cand_logits: torch.Tensor,  # [B,n_layers,K]
    chunk: int = 8192,
) -> torch.Tensor:
    """
    others_logit: [B,n_layers]
    others_logit = logsumexp(full_vocab_logits excluding cand tokens)
    """
    nL, B, _H = H_layers.shape
    V = W.size(0)
    device = H_layers.device

    maxv = torch.full((nL, B), -1e30, device=device, dtype=torch.float32)
    for s in range(0, V, chunk):
        e = min(V, s + chunk)
        Wc = W[s:e]
        logits = torch.einsum("lbh,ch->lbc", H_layers, Wc)
        if b is not None:
            logits = logits + b[s:e].view(1, 1, -1)
        maxv = torch.maximum(maxv, logits.amax(dim=-1).float())

    sumexp_all = torch.zeros((nL, B), device=device, dtype=torch.float32)
    for s in range(0, V, chunk):
        e = min(V, s + chunk)
        Wc = W[s:e]
        logits = torch.einsum("lbh,ch->lbc", H_layers, Wc)
        if b is not None:
            logits = logits + b[s:e].view(1, 1, -1)
        sumexp_all = sumexp_all + torch.exp(logits.float() - maxv.unsqueeze(-1)).sum(dim=-1)

    cand_lbk = cand_logits.permute(1, 0, 2).contiguous().float()  # [nL,B,K]
    sumexp_cand = torch.exp(cand_lbk - maxv.unsqueeze(-1)).sum(dim=-1)  # [nL,B]

    sumexp_rest = (sumexp_all - sumexp_cand).clamp_min(1e-30)
    other = (maxv + torch.log(sumexp_rest)).permute(1, 0).contiguous()  # [B,nL]
    return other


def _pad_trunc_list(xs: List[Any], K: int, pad_value: Any) -> List[Any]:
    if len(xs) == K:
        return xs
    if len(xs) > K:
        return xs[:K]
    return xs + [pad_value] * (K - len(xs))


def _safe_logsumexp_replace_one_in_others(others_logit: float, remove_logit: float, add_logit: float) -> float:
    """others_sum' = others_sum - exp(remove_logit) + exp(add_logit)
    用 log-space 的 max-trick 计算，避免 exp 溢出导致 inf/nan。
    """
    o = torch.tensor([others_logit], dtype=torch.float32)
    rem = torch.tensor([remove_logit], dtype=torch.float32)
    add = torch.tensor([add_logit], dtype=torch.float32)

    m = torch.maximum(o, torch.maximum(rem, add))  # [1]
    new_sum_scaled = (torch.exp(o - m) - torch.exp(rem - m) + torch.exp(add - m)).clamp_min(1e-30)
    return float((m + torch.log(new_sum_scaled)).item())


# def extract_teacher_logits_bucketed_aligned_to_student_cands(
#     obj: Dict[str, Any],
#     rollout_key: str,
#     L: int,
#     K: int,
#     eos_id: int,
#     store_dtype: torch.dtype,
# ) -> torch.Tensor:
#     """
#     直接从 teacher json 取 bucket_logits，生成 teacher_logits_bucketed: [L, K+1]
#     并且与 student cand_ids 的构造规则一致：
#       - topk token_ids pad/trunc 到 K
#       - 如果 chosen 不在 topk_ids：把最后一个 token 替换成 chosen，并对 others_logit 做精确补偿
#     """
#
#     roll = obj[rollout_key][:L]
#     out_bucket: List[List[float]] = []
#
#     for st in roll:
#         topk = st.get("topk", {})
#         chosen = st.get("chosen", {})
#
#         topk_ids = _pad_trunc_list(list(topk.get("token_ids", [])), K, eos_id)
#         topk_ids = [int(x) for x in topk_ids]
#
#         # 优先用 teacher 的 bucket_logits（你 json 里已经有）
#         bucket = topk.get("bucket_logits", None)
#
#         roll = obj[rollout_key][:L]
#         pad_logit = float(torch.finfo(store_dtype).min)  # fp16 下是 -65504，避免 -1e30 -> -inf
#         if isinstance(bucket, list) and len(bucket) >= K + 1:
#             bucket_logits = [float(x) for x in bucket[: (K + 1)]]
#             topk_logits = bucket_logits[:K]
#             others_logit = float(bucket_logits[K])
#         else:
#             # 兜底：用 logits + others_logit
#             lg = _pad_trunc_list(list(topk.get("logits", [])), K, pad_logit)
#             topk_logits = [float(x) for x in lg]
#             others_logit = float(topk.get("others_logit", pad_logit))
#             bucket_logits = topk_logits + [others_logit]
#
#         chosen_id = int(chosen.get("token_id", eos_id))
#         chosen_logit = chosen.get("logit", None)
#         chosen_logit_f = float(chosen_logit) if chosen_logit is not None else pad_logit
#
#         # 与 student cand_ids 一致：确保 chosen 在 cand 内（否则塞最后一个）
#         if chosen_id not in topk_ids:
#             replaced_logit = topk_logits[-1]
#             topk_ids[-1] = chosen_id
#             topk_logits[-1] = chosen_logit_f
#
#             # others 精确补偿：移出 chosen，加回 replaced
#             others_logit = _safe_logsumexp_replace_one_in_others(
#                 others_logit=others_logit,
#                 remove_logit=chosen_logit_f,
#                 add_logit=replaced_logit,
#             )
#             bucket_logits = topk_logits + [others_logit]
#
#         out_bucket.append(bucket_logits)
#
#     teacher_logits_bucketed = torch.tensor(out_bucket, dtype=torch.float32).to(store_dtype)  # [L, K+1]
#     return teacher_logits_bucketed
def extract_teacher_logits_bucketed_aligned_to_student_cands(
    obj: Dict[str, Any],
    rollout_key: str,
    L: int,
    K: int,
    eos_id: int,
    store_dtype: torch.dtype,
) -> torch.Tensor:
    roll = obj[rollout_key][:L]
    out_bucket: List[List[float]] = []

    pad_logit = float(torch.finfo(store_dtype).min)  # fp16: -65504
    bad_thr = pad_logit + 1.0  # 简单阈值：接近 pad 就认为坏

    for st in roll:
        topk = st.get("topk", {})
        chosen = st.get("gold", {})

        topk_ids = _pad_trunc_list(list(topk.get("token_ids", [])), K, eos_id)
        topk_ids = [int(x) for x in topk_ids]

        # 先拿 “可靠来源”
        lg = _pad_trunc_list(list(topk.get("logits", [])), K, pad_logit)
        topk_logits_fallback = [float(x) for x in lg]
        others_logit_fallback = float(topk.get("others_logit", pad_logit))

        # 再尝试用 bucket_logits，但要校验最后一个
        bucket = topk.get("bucket_logits", None)
        use_bucket = isinstance(bucket, list) and len(bucket) >= K + 1
        if use_bucket:
            bucket_last = float(bucket[K])
            # bucket_last 只要是 nan/inf 或接近 pad，都判为坏，回退
            if (not math.isfinite(bucket_last)) or (bucket_last <= bad_thr):
                use_bucket = False

        if use_bucket:
            bucket_logits = [float(x) for x in bucket[: (K + 1)]]
            topk_logits = bucket_logits[:K]
            others_logit = float(bucket_logits[K])
        else:
            topk_logits = topk_logits_fallback
            others_logit = others_logit_fallback
            bucket_logits = topk_logits + [others_logit]

        chosen_id = int(chosen.get("token_id", eos_id))
        chosen_logit = chosen.get("logit", None)
        chosen_logit_f = float(chosen_logit) if chosen_logit is not None else pad_logit

        if chosen_id not in topk_ids:
            replaced_logit = topk_logits[-1]
            topk_ids[-1] = chosen_id
            topk_logits[-1] = chosen_logit_f
            others_logit = _safe_logsumexp_replace_one_in_others(
                others_logit=others_logit,
                remove_logit=chosen_logit_f,
                add_logit=replaced_logit,
            )
            bucket_logits = topk_logits + [others_logit]

        out_bucket.append(bucket_logits)

    return torch.tensor(out_bucket, dtype=torch.float32).to(store_dtype)


@torch.no_grad()
def extract_bucket_logits_batch(
    model_small,
    tok_small,
    batch_objs: List[Dict[str, Any]],
    prompt_key: str,
    rollout_key: str,
    max_seq_len: int,
    apply_final_norm: bool,
    store_dtype: torch.dtype,
    logsumexp_chunk: int,
    emb_layer_dim: int,
    layer_emb_normalize_pos: bool,
):
    model_small.eval()
    dev = next(model_small.parameters()).device

    tok_small.padding_side = "left"
    tok_small.truncation_side = "left"
    if tok_small.pad_token is None:
        tok_small.pad_token = tok_small.eos_token

    prompts = [x[prompt_key] for x in batch_objs]
    # teacher_ids_list = [[st["chosen"]["token_id"] for st in x[rollout_key]] for x in batch_objs]
    teacher_ids_list = [[st["gold"]["token_id"] for st in x[rollout_key]] for x in batch_objs]
    topk_ids_list = [[st["topk"]["token_ids"] for st in x[rollout_key]] for x in batch_objs]

    B = len(prompts)
    lengths = [len(t) for t in teacher_ids_list]
    T = max(lengths) if lengths else 0
    if T == 0:
        raise RuntimeError("Empty rollout/teacher tokens")

    K = len(topk_ids_list[0][0])
    eos_id = tok_small.eos_token_id
    if eos_id is None:
        raise RuntimeError("tokenizer.eos_token_id is None")

    max_prompt_len = max(1, max_seq_len - T)

    enc = tok_small(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_prompt_len,
        add_special_tokens=True,
    )
    input_ids = enc["input_ids"].to(dev)
    attention_mask = enc["attention_mask"].to(dev)

    layers = get_transformer_layers(model_small)
    n_layers = len(layers)
    catcher = LayerLastHiddenCatcher(layers)
    lm_head, final_norm = get_lm_head_and_final_norm(model_small)
    W = lm_head.weight
    b = lm_head.bias if getattr(lm_head, "bias", None) is not None else None
    V = W.size(0)

    cand_ids = torch.empty((B, T, K), dtype=torch.int32, device="cpu")
    bucket_logits = torch.empty((B, T, n_layers, K + 1), dtype=store_dtype, device="cpu")

    layer_table = make_sinusoidal_layer_emb(
        n_layers=n_layers,
        dim=emb_layer_dim,
        normalize_pos=layer_emb_normalize_pos,
        device="cpu",
        dtype=store_dtype,
    )
    layer_emb = layer_table.view(1, 1, n_layers, emb_layer_dim).expand(B, T, -1, -1).contiguous()

    # step0：prompt
    last_pos = attention_mask.sum(dim=1) - 1
    pos_ids = make_position_ids(attention_mask)
    catcher.begin(last_pos=last_pos)

    out = model_small(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=pos_ids,
        use_cache=True,
    )
    past = out.past_key_values

    H_layers = catcher.stack()  # [n_layers,B,H]
    if apply_final_norm and (final_norm is not None):
        H_layers = final_norm(H_layers)

    H = H_layers.size(-1)
    history_c = torch.zeros((B, T, n_layers, H), dtype=store_dtype, device="cpu")

    for t in range(T):
        active = torch.tensor([t < l for l in lengths], device=dev, dtype=torch.bool)
        if not active.any():
            break

        # 保存每层最后位置 hidden state
        history_c[:, t, :, :] = H_layers.permute(1, 0, 2).contiguous().to("cpu", dtype=store_dtype)

        cand = torch.full((B, K), eos_id, dtype=torch.long, device=dev)
        teacher_t = torch.full((B,), eos_id, dtype=torch.long, device=dev)

        for i in range(B):
            if t < lengths[i]:
                tid = teacher_ids_list[i][t]
                if tid >= V:
                    raise RuntimeError(f"teacher token_id {tid} >= vocab_size {V}. tokenizer/vocab 可能不一致。")
                teacher_t[i] = tid

                ids = topk_ids_list[i][t]
                if len(ids) != K:
                    ids = (ids + [eos_id] * K)[:K]
                cand[i, :] = torch.tensor(ids, dtype=torch.long, device=dev)

                if not (cand[i] == teacher_t[i]).any().item():
                    cand[i, -1] = teacher_t[i]

        cand_ids[:, t, :] = cand.to("cpu", dtype=torch.int32)

        # cand logits
        Wcand = W[cand]  # [B,K,H]
        logits_lbk = torch.einsum("lbh,bkh->lbk", H_layers, Wcand)  # [n_layers,B,K]
        if b is not None:
            logits_lbk = logits_lbk + b[cand].unsqueeze(0)
        logits_blk = logits_lbk.permute(1, 0, 2).contiguous()  # [B,n_layers,K]

        other_bnL = layer_other_logit_chunked(
            H_layers=H_layers,
            W=W,
            b=b,
            cand_logits=logits_blk,
            chunk=logsumexp_chunk,
        )

        out_blk1 = torch.empty((B, n_layers, K + 1), device=dev, dtype=logits_blk.dtype)
        out_blk1[:, :, :K] = logits_blk
        out_blk1[:, :, K] = other_bnL

        bucket_logits[active.cpu(), t, :, :] = out_blk1[active].to("cpu", dtype=store_dtype)

        if t == T - 1:
            break

        next_tok = torch.where(active, teacher_t, torch.full_like(teacher_t, eos_id)).unsqueeze(1)

        attention_mask = torch.cat(
            [attention_mask, torch.ones((B, 1), dtype=attention_mask.dtype, device=dev)],
            dim=1,
        )
        pos_last = make_position_ids(attention_mask)[:, -1:].to(dev)

        catcher.begin(last_pos=None)
        out = model_small(
            input_ids=next_tok,
            attention_mask=attention_mask,
            position_ids=pos_last,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values

        H_layers = catcher.stack()
        if apply_final_norm and (final_norm is not None):
            H_layers = final_norm(H_layers)

    catcher.close()
    return {
        "cand_ids": cand_ids,
        "student_layer_logits_bucketed": bucket_logits,
        "history_c": history_c,
        "layer_emb": layer_emb,
        "lengths": lengths,
        "K": K,
        "n_layers": n_layers,
        "hidden_size": H,
        "emb_layer_dim": emb_layer_dim,
    }


def load_jsonl(path: str, limit: int = 0) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
            if limit > 0 and len(data) >= limit:
                break
    return data


def main():
    ap = argparse.ArgumentParser()
    model_path = "/path/to/student"
    model_space = "model"
    datasets = "dataset"
    ap.add_argument("--small_model_dir", type=str, default=f"{model_path}")
    ap.add_argument("--input_jsonl", type=str, default=f"out/{model_space}/{datasets}/teacher_rollout.jsonl") #out/llama/Sumsam/teacher_rollout.jsonl
    ap.add_argument("--output_jsonl", type=str, default=f"out/{model_space}/{datasets}/LayerStudentTeacherBucketInput.jsonl")
    ap.add_argument("--logits_dir", type=str, default=f"logits_dir_bucket/{model_space}/{datasets}")
    ap.add_argument("--prompt_key", type=str, default="prompt")
    ap.add_argument("--rollout_key", type=str, default="rollout")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_seq_len", type=int, default=1024)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--store_dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--apply_final_norm", type=int, default=1)
    ap.add_argument("--logsumexp_chunk", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=5000)  # 只处理前5000个样本

    # layer_emb
    ap.add_argument("--emb_layer_dim", type=int, default=1)
    ap.add_argument("--layer_emb_normalize_pos", type=int, default=1)

    # debug: 只跑第一个 batch 打印并退出
    ap.add_argument("--debug_stop_after_first_batch", type=int, default=0)

    args = ap.parse_args()
    os.makedirs(args.logits_dir, exist_ok=True)

    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    store_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.store_dtype]

    tok = AutoTokenizer.from_pretrained(args.small_model_dir, trust_remote_code=True)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"

    model = AutoModelForCausalLM.from_pretrained(
        args.small_model_dir,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)

    model.eval()

    data = load_jsonl(args.input_jsonl, limit=args.limit)

    with open(args.output_jsonl, "w", encoding="utf-8") as out_f:
        bs = args.batch_size
        for s in tqdm(range(0, len(data), bs), desc="Extract student+teacher bucket + history_c + layer_emb"):
            batch = data[s:s+bs]

            pack = extract_bucket_logits_batch(
                model_small=model,
                tok_small=tok,
                batch_objs=batch,
                prompt_key=args.prompt_key,
                rollout_key=args.rollout_key,
                max_seq_len=args.max_seq_len,
                apply_final_norm=bool(args.apply_final_norm),
                store_dtype=store_dtype,
                logsumexp_chunk=args.logsumexp_chunk,
                emb_layer_dim=args.emb_layer_dim,
                layer_emb_normalize_pos=bool(args.layer_emb_normalize_pos),
            )

            cand_ids = pack["cand_ids"]  # [B,T,K]
            student_bucket = pack["student_layer_logits_bucketed"]  # [B,T,n_layers,K+1]
            history_c = pack["history_c"]  # [B,T,n_layers,H]
            layer_emb = pack["layer_emb"]  # [B,T,n_layers,emb_layer_dim]
            lengths = pack["lengths"]
            K = pack["K"]

            eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0


            # 保存每个样本
            for i, obj in enumerate(batch):
                idx = s + i
                L = lengths[i]
                save_path = os.path.join(args.logits_dir, f"small_layer_bucket_{idx:07d}.pt")

                teacher_logits_bucketed = extract_teacher_logits_bucketed_aligned_to_student_cands(
                    obj=obj,
                    rollout_key=args.rollout_key,
                    L=L,
                    K=K,
                    eos_id=eos_id,
                    store_dtype=store_dtype,
                )

                payload = {
                    "cand_ids": cand_ids[i, :L].contiguous(),
                    "student_layer_logits_bucketed": student_bucket[i, :L].contiguous(),
                    "history_c": history_c[i, :L].contiguous(),
                    "layer_emb": layer_emb[i, :L].contiguous(),
                    "teacher_logits_bucketed": teacher_logits_bucketed.contiguous(),
                    "K": int(K),
                    "K_plus_others": int(K + 1),
                    "apply_final_norm": bool(args.apply_final_norm),
                    "emb_layer_dim": int(args.emb_layer_dim),
                }


                torch.save(payload, save_path)

                out_obj = dict(obj)
                out_obj["small_model"] = os.path.basename(args.small_model_dir.rstrip("/"))
                out_obj["small_layer_bucket_path"] = save_path
                out_obj["shapes"] = {
                    "cand_ids": [int(L), int(K)],
                    "student_layer_logits_bucketed": [int(L), int(student_bucket.size(2)), int(K + 1)],
                    "history_c": [int(L), int(student_bucket.size(2)), int(history_c.size(-1))],
                    "layer_emb": [int(L), int(student_bucket.size(2)), int(args.emb_layer_dim)],
                    "teacher_logits_bucketed": [int(L), int(K + 1)],
                }
                out_obj["store_dtype"] = args.store_dtype
                out_f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")

    print("done:", args.output_jsonl)


if __name__ == "__main__":
    main()


# mkdir -p logs
# LOG="logs/extract_layer_buckets_$(date +%Y%m%d_%H%M%S).log"
#
# nohup python main.py extract-layer-buckets > "$LOG" 2>&1 &
# echo "PID=$!  LOG=$LOG"



# readlink -f ../../cuda-12.1
# ls -l ../../cuda-12.1/bin/nvcc
# export CUDA_HOME=$(readlink -f ../../cuda-12.1)
# export PATH=$CUDA_HOME/bin:$PATH
# export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
