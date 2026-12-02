# -*- coding: utf-8 -*-
"""
DeepSpeed 多卡数据并行 teacher-forcing 版（不重复跑数据、不写冲突）

用法：
  deepspeed --num_gpus=4 teacherProb.py 2>&1 | tee log.txt

输入样本优先支持：
  1) {"prompt": "...", "label": "..."}
  2) {"prompt": "...", "target": "..."}
  3) {"prompt": "...", "full_text": "<prompt + continuation>"}

输出：
  out/llama/Sumsam/teacher_rollout.rank0.jsonl
  out/llama/Sumsam/teacher_rollout.rank1.jsonl
  ...
  （可选合并）out/llama/Sumsam/teacher_rollout.jsonl

说明：
  - 每一步都基于 ground-truth prefix 提取老师模型“下一个 token”的分布
  - rollout 里的 gold 字段对应真实 token，不再是模型自由生成的 chosen token
"""

import os
import sys
import json
from typing import Any, Dict, List, Optional, Tuple

import torch
import deepspeed
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


def _logsumexp_except_topk(logits_1d: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    vocab = logits_1d.size(0)
    mask = torch.ones(vocab, dtype=torch.bool, device=logits_1d.device)
    mask[topk_ids] = False
    return torch.logsumexp(logits_1d[mask], dim=0)


def _resolve_prompt_and_target(sample: Dict[str, Any]) -> Tuple[str, str]:
    prompt = sample.get("prompt", "")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("missing_or_empty_prompt")

    target = sample.get("target", None)
    if isinstance(target, str) and target:
        return prompt, target

    label = sample.get("label", None)
    if isinstance(label, str) and label:
        return prompt, label

    full_text = sample.get("full_text", None)
    if isinstance(full_text, str) and full_text:
        if full_text.startswith(prompt) and len(full_text) > len(prompt):
            return prompt, full_text[len(prompt):]
        raise ValueError("full_text_missing_continuation_or_not_prefixed_by_prompt")

    raise ValueError("missing_target_or_nonempty_full_text")


@torch.no_grad()
def generate_rollout(
    sample: Dict[str, Any],
    tok: AutoTokenizer,
    model: torch.nn.Module,
    *,
    device: str,
    max_new_tokens: int = 128,
    topk: int = 50,
    do_sample: bool = False,
    temperature: float = 1.0,
) -> Dict[str, Any]:
    # do_sample 在 teacher forcing 中不再使用，但保留参数以尽量少改调用侧。
    del do_sample

    prompt_text, target_text = _resolve_prompt_and_target(sample)

    prompt_enc = tok(prompt_text, add_special_tokens=False, return_tensors="pt")
    target_enc = tok(target_text, add_special_tokens=False, return_tensors="pt")

    prompt_ids = prompt_enc["input_ids"].to(device)
    prompt_attention_mask = prompt_enc.get("attention_mask", None)
    if prompt_attention_mask is not None:
        prompt_attention_mask = prompt_attention_mask.to(device)

    target_ids = target_enc["input_ids"].to(device)
    target_len = int(target_ids.size(1))
    if target_len == 0:
        raise ValueError("empty_target_after_tokenization")

    max_steps = min(max_new_tokens, target_len)

    input_ids = prompt_ids
    attention_mask = prompt_attention_mask
    rollout: List[Dict[str, Any]] = []

    for step in range(max_steps):
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        next_logits_raw = out.logits[0, -1, :].float()  # [vocab]
        scaled_logits = next_logits_raw / max(temperature, 1e-8)

        k = min(topk, int(next_logits_raw.size(0)))
        top_vals, top_ids = torch.topk(next_logits_raw, k=k, largest=True, sorted=True)
        top_scaled_vals = scaled_logits[top_ids]
        others_logit = _logsumexp_except_topk(next_logits_raw, top_ids)
        others_scaled_logit = _logsumexp_except_topk(scaled_logits, top_ids)

        bucket_logits = torch.cat([top_vals, others_logit.unsqueeze(0)], dim=0)  # raw logit buckets
        bucket_scaled_logits = torch.cat([top_scaled_vals, others_scaled_logit.unsqueeze(0)], dim=0)
        bucket_probs = torch.softmax(bucket_scaled_logits, dim=0)
        full_probs = torch.softmax(scaled_logits, dim=0)
        full_log_probs = torch.log_softmax(scaled_logits, dim=0)

        gold_id = int(target_ids[0, step].item())
        gold_logit = float(next_logits_raw[gold_id].item())
        gold_prob = float(full_probs[gold_id].item())
        gold_logprob = float(full_log_probs[gold_id].item())
        gold_token_str = tok.decode([gold_id], clean_up_tokenization_spaces=False)

        gold_in_topk = bool((top_ids == gold_id).any().item())
        if gold_in_topk:
            idx = int((top_ids == gold_id).nonzero(as_tuple=False)[0].item())
            gold_bucket_prob = float(bucket_probs[idx].item())
        else:
            gold_bucket_prob = float(bucket_probs[-1].item())

        rollout.append(
            {
                "step": step,
                "topk": {
                    "token_ids": [int(x) for x in top_ids.tolist()],
                    "logits": [float(x) for x in top_vals.tolist()],
                    "others_logit": float(others_logit.item()),
                    "bucket_logits": [float(x) for x in bucket_logits.tolist()],
                    "probs": [float(x) for x in bucket_probs.tolist()],
                },
                "gold": {
                    "token_id": gold_id,
                    "token": gold_token_str,
                    "logit": gold_logit,
                    "prob": gold_prob,
                    "logprob": gold_logprob,
                    "in_topk": gold_in_topk,
                    "bucket_prob": gold_bucket_prob,
                },
            }
        )

        # 关键：teacher forcing，拼回 ground-truth token，而不是模型自己生成的 token
        gold_id_t = target_ids[:, step:step + 1]
        input_ids = torch.cat([input_ids, gold_id_t], dim=1)
        if attention_mask is not None:
            attention_mask = torch.cat(
                [attention_mask, torch.ones((attention_mask.size(0), 1), device=device, dtype=attention_mask.dtype)],
                dim=1,
            )

    out_sample = dict(sample)
    out_sample["teacher_forcing"] = True
    out_sample["target_text"] = target_text
    out_sample["target_token_count"] = target_len
    out_sample["truncated_target_token_count"] = max(0, target_len - max_steps)
    out_sample["rollout"] = rollout
    out_sample["generated"] = target_text  # 保留旧字段名，避免下游代码直接崩；这里表示强制喂入的 target 文本
    return out_sample


def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON at {path}:{line_no}: {e}") from e


def _get_local_rank_from_argv() -> int:
    # DeepSpeed 会传 --local_rank=N
    for i, x in enumerate(sys.argv):
        if x.startswith("--local_rank="):
            return int(x.split("=", 1)[1])
        if x == "--local_rank" and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
    return int(os.environ.get("LOCAL_RANK", "0"))


def merge_rank_outputs(output_dir: str, dataname: str, world_size: int):
    final_path = os.path.join(output_dir, "teacher_rollout.jsonl")
    rank_paths = [os.path.join(output_dir, f"teacher_rollout.rank{r}.jsonl") for r in range(world_size)]
    with open(final_path, "w", encoding="utf-8") as out_f:
        for rp in rank_paths:
            if not os.path.exists(rp):
                continue
            with open(rp, "r", encoding="utf-8") as in_f:
                for line in in_f:
                    out_f.write(line)
    print(f"[rank0] merged -> {final_path}")


if __name__ == "__main__":
    # =================== 你的配置区 ===================
    # model_id = "LLM-Research/gemma-2-9b"
    model_space = "qwen"  # llama  gemma  qwen
    dataname = "simplebooks"  # aqua_rat spider  Sumsam  wikitext  lambada   ptb   babylm10m minipile  bookcorpusopen simplebooks  arc_challenge gsm8k translate e_snli
    inputjsonpath = f"data/jsonData/{dataname}/train_prompt_label.jsonl"
    output_dir = f"out/{model_space}/{dataname}"

    model_path = "/path/to/teacher"

    max_new_tokens = 512  # teacher forcing 下表示最多提取多少个 target token 的老师分布
    topk = 100
    do_sample = False     # 保留该配置，但 teacher forcing 中不会使用
    temperature = 1.0
    seed = 0
    limit: Optional[int] = 500   # 每个rank最多处理多少条（按“自己分到的条数”计数），None=不限制
    merge_on_rank0 = True         # 结束后 rank0 合并所有 rank 输出
    # =================================================

    os.makedirs(output_dir, exist_ok=True)

    if seed is not None:
        torch.manual_seed(seed)

    # 1) 分布式信息
    local_rank = _get_local_rank_from_argv()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", str(local_rank)))

    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"

    # 2) 初始化分布式（DeepSpeed launcher 已经设置好环境变量）
    deepspeed.init_distributed()

    # 3) tokenizer/model（每个rank加载到自己那张卡；数据并行靠分片加速吞吐）

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)

    # dtype：优先 bf16（很多服务器卡支持），不支持再用 fp16
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(local_rank)[0] >= 8  # A100/H100 常见
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,  # 替代 torch_dtype（你日志里提示 deprecated）
        trust_remote_code=True,
    ).to(device)
    model.eval()

    # 4) DeepSpeed 配置（只为包装分布式环境；推理阶段不搞 ZeRO stage2）
    # 必须满足：train_batch_size = micro_batch_per_gpu * grad_acc * world_size
    micro = 1
    grad_acc = 1
    train_batch = micro * grad_acc * world_size

    ds_config = {
        "train_micro_batch_size_per_gpu": micro,
        "gradient_accumulation_steps": grad_acc,
        "train_batch_size": train_batch,

        "bf16": {"enabled": bool(use_bf16)},
        "fp16": {"enabled": bool(not use_bf16)},

        "zero_optimization": {"stage": 0},
        "steps_per_print": 999999,  # 少打点 deepspeed 自己的训练日志
    }

    engine, _, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=[],  # 推理不需要 optimizer
        config=ds_config,
    )
    engine.eval()

    # 5) 每个rank写自己的文件，避免写冲突
    out_path_rank = os.path.join(output_dir, f"teacher_rollout.rank{rank}.jsonl")

    # 6) 按 rank 分片处理数据：i % world_size == rank
    processed = 0
    pbar = None
    if rank == 0:
        pbar = tqdm(desc="Generating teacher-forced rollouts (rank0)", unit="sample", dynamic_ncols=True)

    with open(out_path_rank, "w", encoding="utf-8") as out_f:
        for i, sample in enumerate(iter_jsonl(inputjsonpath)):
            if (i % world_size) != rank:
                continue

            if limit is not None and processed >= limit:
                break

            prompt = sample.get("prompt", "")
            if not isinstance(prompt, str) or not prompt:
                sample_out = dict(sample)
                sample_out["rollout"] = []
                sample_out["generated"] = ""
                sample_out["error"] = "missing_or_empty_prompt"
                out_f.write(json.dumps(sample_out, ensure_ascii=False) + "\n")
                processed += 1
                if pbar is not None:
                    pbar.update(1)
                continue

            try:
                result = generate_rollout(
                    sample,
                    tok,
                    engine,  # 用 deepspeed engine
                    device=device,
                    max_new_tokens=max_new_tokens,
                    topk=topk,
                    do_sample=do_sample,
                    temperature=temperature,
                )
            except Exception as e:
                sample_out = dict(sample)
                sample_out["rollout"] = []
                sample_out["generated"] = ""
                sample_out["error"] = str(e)
                out_f.write(json.dumps(sample_out, ensure_ascii=False) + "\n")
                processed += 1
                if pbar is not None:
                    pbar.update(1)
                continue

            out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
            processed += 1
            if pbar is not None:
                pbar.update(1)

            if processed % 50 == 0:
                print(f"[rank{rank}] processed {processed} samples...")

    if pbar is not None:
        pbar.close()

    print(f"[rank{rank}] done. output saved to: {out_path_rank}")

    # 7) barrier + rank0 合并
    try:
        deepspeed.comm.barrier()
    except Exception:
        pass

    if merge_on_rank0 and rank == 0 and world_size > 1:
        merge_rank_outputs(output_dir, dataname, world_size)


# CUDA_VISIBLE_DEVICES=0,1
# deepspeed --num_gpus 2 main.py teacher-rollout
