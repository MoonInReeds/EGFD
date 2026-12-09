# -*- coding: utf-8 -*-
"""Train a student model with bucketed SoftKD plus the VF layer-transition loss."""

import argparse
import copy
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

from utils.soft_kd import build_softkd_train_val_from_stage_jsonl, SoftKDCollator, SoftKDTrainer


def build_model_and_tokenizer(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[args.dtype]

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        torch_dtype=dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )
    return model, tokenizer


def build_frozen_coarse_head(model: torch.nn.Module) -> torch.nn.Module:
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if head is None:
        head = getattr(model, "lm_head", None)
    if head is None:
        raise RuntimeError("Cannot find output head via get_output_embeddings() or lm_head.")

    coarse_head = copy.deepcopy(head).eval()
    for p in coarse_head.parameters():
        p.requires_grad_(False)
    return coarse_head


def make_training_args(args) -> TrainingArguments:
    common = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_sched,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        max_grad_norm=args.max_grad_norm,
        remove_unused_columns=False,
        report_to=[],
        bf16=(args.dtype == "bf16"),
        fp16=(args.dtype == "fp16"),
    )
    if args.deepspeed_config:
        common["deepspeed"] = args.deepspeed_config
    return TrainingArguments(**common)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True, help="Student/base model path or HF id.")
    parser.add_argument("--input_jsonl", required=True, help="Teacher rollout jsonl.")
    parser.add_argument("--vf_ckpt", required=True, help="Trained VFNet checkpoint.")
    parser.add_argument("--output_dir", default="outputs/soft_flow_kd")
    parser.add_argument("--c_dim", type=int, required=True, help="Hidden size of the student model.")
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--trust_remote_code", action="store_true")

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--lr_sched", default="cosine")
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_strategy", choices=["no", "steps", "epoch"], default="steps")
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--deepspeed_config", default="")

    parser.add_argument("--kd_alpha", type=float, default=0.5)
    parser.add_argument("--kd_temperature", type=float, default=2.0)
    parser.add_argument("--vf_layer_alpha", type=float, default=0.1)
    parser.add_argument("--vf_layer_n_euler", type=int, default=1)
    parser.add_argument("--vf_layer_tau", type=float, default=0.01)
    parser.add_argument("--vf_layer_beta", type=float, default=1.0)
    parser.add_argument("--vf_layer_max_w", type=float, default=50.0)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model, tokenizer = build_model_and_tokenizer(args)
    train_ds, val_ds = build_softkd_train_val_from_stage_jsonl(
        jsonl_path=args.input_jsonl,
        tokenizer=tokenizer,
        max_len=args.max_seq_len,
        val_ratio=0.0,
    )

    trainer = SoftKDTrainer(
        model=model,
        args=make_training_args(args),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=SoftKDCollator(pad_token_id=tokenizer.pad_token_id),
        tokenizer=tokenizer,
        c_dim=args.c_dim,
        kd_alpha=args.kd_alpha,
        kd_temperature=args.kd_temperature,
        vf_ckpt_path=args.vf_ckpt,
        coarse_head=build_frozen_coarse_head(model),
        vf_layer_alpha=args.vf_layer_alpha,
        vf_layer_n_euler=args.vf_layer_n_euler,
        vf_layer_tau=args.vf_layer_tau,
        vf_layer_beta=args.vf_layer_beta,
        vf_layer_max_w=args.vf_layer_max_w,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)
        with open(os.path.join(args.output_dir, "train_config.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
