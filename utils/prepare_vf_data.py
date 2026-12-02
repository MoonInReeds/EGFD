# -*- coding: utf-8 -*-
"""Run teacher rollout and student layer-bucket extraction in one command."""

import argparse
import os

import torch

from utils.teacher_rollout_cli import main as teacher_rollout_main
from utils.extract_layer_buckets import main as extract_layer_buckets_main


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_model_dir", required=True, help="Teacher model path or HF id.")
    parser.add_argument("--student_model_dir", required=True, help="Student model path or HF id.")
    parser.add_argument("--input_jsonl", required=True, help='Rows with "prompt" and "label"/"target".')
    parser.add_argument("--output_dir", default="outputs")

    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--store_dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trust_remote_code", action="store_true")
    return parser.parse_args()


def run_teacher_rollout(args, teacher_rollout_jsonl):
    import sys

    old_argv = sys.argv
    sys.argv = [
        "main.py teacher-rollout",
        "--model_dir", args.teacher_model_dir,
        "--input_jsonl", args.input_jsonl,
        "--output_jsonl", teacher_rollout_jsonl,
        "--topk", str(args.topk),
        "--max_new_tokens", str(args.max_new_tokens),
        "--dtype", args.dtype,
        "--device", args.device,
        "--limit", str(args.limit),
    ]
    if args.trust_remote_code:
        sys.argv.append("--trust_remote_code")
    try:
        teacher_rollout_main()
    finally:
        sys.argv = old_argv
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_layer_bucket_extraction(args, teacher_rollout_jsonl, vf_train_jsonl, logits_dir):
    import sys

    old_argv = sys.argv
    sys.argv = [
        "main.py extract-layer-buckets",
        "--small_model_dir", args.student_model_dir,
        "--input_jsonl", teacher_rollout_jsonl,
        "--output_jsonl", vf_train_jsonl,
        "--logits_dir", logits_dir,
        "--batch_size", str(args.batch_size),
        "--max_seq_len", str(args.max_seq_len),
        "--dtype", args.dtype,
        "--store_dtype", args.store_dtype,
        "--limit", str(args.limit),
    ]
    try:
        extract_layer_buckets_main()
    finally:
        sys.argv = old_argv


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    teacher_rollout_jsonl = os.path.join(args.output_dir, "teacher_rollout.jsonl")
    vf_train_jsonl = os.path.join(args.output_dir, "LayerStudentTeacherBucketInput.jsonl")
    logits_dir = os.path.join(args.output_dir, "logits_dir_bucket")

    run_teacher_rollout(args, teacher_rollout_jsonl)
    run_layer_bucket_extraction(args, teacher_rollout_jsonl, vf_train_jsonl, logits_dir)

    print("teacher rollout:", teacher_rollout_jsonl)
    print("vf training jsonl:", vf_train_jsonl)
    print("bucket tensors:", logits_dir)


if __name__ == "__main__":
    main()
