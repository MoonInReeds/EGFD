# -*- coding: utf-8 -*-
"""Single-process teacher-forcing rollout exporter."""

import argparse
import json
import os

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.teacher_rollout import generate_rollout, iter_jsonl


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True, help="Teacher model path or HF id.")
    parser.add_argument("--input_jsonl", required=True, help='Rows with "prompt" and "label"/"target".')
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output_jsonl) or ".", exist_ok=True)

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    ).to(args.device)
    model.eval()

    rows = iter_jsonl(args.input_jsonl)
    if args.limit > 0:
        rows = (row for i, row in enumerate(rows) if i < args.limit)

    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        for row in tqdm(rows, desc="teacher rollout"):
            out = generate_rollout(
                row,
                tok,
                model,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                topk=args.topk,
                temperature=args.temperature,
            )
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
