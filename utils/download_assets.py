# -*- coding: utf-8 -*-
"""Download models and prepare datasets for the reproduction pipeline."""

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def write_jsonl(rows: Iterable[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_limit(rows: List[Dict], limit: int, seed: int) -> List[Dict]:
    if limit <= 0 or limit >= len(rows):
        return rows
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    keep = sorted(idx[:limit])
    return [rows[i] for i in keep]


def save_splits(out_dir: Path, splits: Dict[str, List[Dict]], meta: Dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        write_jsonl(rows, out_dir / f"{split_name}_prompt_label.jsonl")
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def download_model(args) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.provider == "hf":
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(
            repo_id=args.model_id,
            local_dir=str(output_dir / args.local_name) if args.local_name else None,
            cache_dir=str(output_dir) if not args.local_name else None,
            local_dir_use_symlinks=False,
            resume_download=True,
        )
    elif args.provider == "modelscope":
        from modelscope.hub.snapshot_download import snapshot_download

        if args.local_name:
            local_dir = snapshot_download(args.model_id, local_dir=str(output_dir / args.local_name))
        else:
            local_dir = snapshot_download(args.model_id, cache_dir=str(output_dir))
    else:
        raise ValueError(f"Unknown provider: {args.provider}")

    print("model_dir:", local_dir)


def build_gsm8k(args) -> None:
    from datasets import load_dataset

    def prompt(question: str) -> str:
        return (
            "Answer the following math word problem.\n"
            "Show the reasoning process and give the final answer.\n\n"
            f"Question:\n{question.strip()}\n\n"
            "Answer:"
        )

    def convert(items) -> List[Dict]:
        return [{"prompt": prompt(ex["question"]), "label": ex["answer"].strip()} for ex in items]

    ds = load_dataset("openai/gsm8k", "main")
    train = list(ds["train"])
    test = list(ds["test"])
    random.Random(args.seed).shuffle(train)
    val = train[: args.val_size]
    train = train[args.val_size :]

    splits = {
        "train": sample_limit(convert(train), args.max_train, args.seed),
        "val": sample_limit(convert(val), args.max_val, args.seed),
        "test": sample_limit(convert(test), args.max_test, args.seed),
    }
    save_splits(
        Path(args.output_dir),
        splits,
        {"dataset": "openai/gsm8k", "config": "main", "seed": args.seed},
    )


def build_samsum(args) -> None:
    from datasets import load_dataset

    def prompt(dialogue: str) -> str:
        return (
            "Summarize the following dialogue.\n\n"
            f"Dialogue:\n{dialogue.strip()}\n\n"
            "Summary:"
        )

    def convert(items) -> List[Dict]:
        return [{"prompt": prompt(ex["dialogue"]), "label": ex["summary"].strip()} for ex in items]

    ds = load_dataset("Samsung/samsum")
    splits = {
        "train": sample_limit(convert(ds["train"]), args.max_train, args.seed),
        "val": sample_limit(convert(ds["validation"]), args.max_val, args.seed),
        "test": sample_limit(convert(ds["test"]), args.max_test, args.seed),
    }
    save_splits(Path(args.output_dir), splits, {"dataset": "Samsung/samsum", "seed": args.seed})


def build_esnli(args) -> None:
    from datasets import load_dataset

    def clean(x) -> str:
        return "" if x is None else str(x).strip()

    def prompt(premise: str, hypothesis: str) -> str:
        return (
            "Determine the relationship between the premise and the hypothesis.\n"
            "Please reason step by step, then give the final answer as one of: "
            "entailment, neutral, contradiction.\n\n"
            f"Premise:\n{premise}\n\n"
            f"Hypothesis:\n{hypothesis}\n\n"
            "Reasoning:"
        )

    def convert(items, label_feature) -> List[Dict]:
        rows = []
        for ex in items:
            label_id = ex.get("label")
            if label_id is None or label_id < 0:
                continue
            explanations = [clean(ex.get(f"explanation_{i}", "")) for i in range(1, 4)]
            rationale = next((x for x in explanations if x), "")
            premise = clean(ex.get("premise"))
            hypothesis = clean(ex.get("hypothesis"))
            if not premise or not hypothesis or not rationale:
                continue
            final_answer = label_feature.int2str(label_id)
            rows.append(
                {
                    "prompt": prompt(premise, hypothesis),
                    "label": f"{rationale}\n\nFinal Answer: {final_answer}",
                    "final_answer": final_answer,
                }
            )
        return rows

    ds = load_dataset("esnli", trust_remote_code=True)
    label_feature = ds["train"].features["label"]
    splits = {
        "train": sample_limit(convert(ds["train"], label_feature), args.max_train, args.seed),
        "val": sample_limit(convert(ds["validation"], label_feature), args.max_val, args.seed),
        "test": sample_limit(convert(ds["test"], label_feature), args.max_test, args.seed),
    }
    save_splits(Path(args.output_dir), splits, {"dataset": "esnli", "seed": args.seed})


def build_simplebooks(args) -> None:
    """Prepare the SimpleBooks-style text corpus used in the experiments.

    This follows the dataset source used in the original download script:
    liuyanchen1015/VALUE_wikitext103_got.
    """
    from datasets import load_dataset

    ds = load_dataset(args.dataset_name)
    prompt_chars = int(args.prompt_chars)
    min_total_chars = int(args.min_total_chars)
    text_fields = ["text", "sentence"]

    def pick_text(ex: Dict) -> str:
        for key in text_fields:
            value = ex.get(key)
            if value is not None:
                text = str(value).strip()
                if text:
                    return text
        return ""

    def convert(items) -> List[Dict]:
        rows = []
        for ex in items:
            text = pick_text(ex)
            if len(text) < min_total_chars:
                continue
            split_at = min(prompt_chars, len(text))
            rows.append(
                {
                    "prompt": text[:split_at],
                    "label": text[split_at:],
                    "full_text": text,
                }
            )
        return rows

    split_names = list(ds.keys())
    train_name = "train" if "train" in ds else split_names[0]
    val_name = "validation" if "validation" in ds else ("val" if "val" in ds else None)
    test_name = "test" if "test" in ds else None

    train_rows = sample_limit(convert(ds[train_name]), args.max_train, args.seed)
    if val_name is not None:
        val_rows = sample_limit(convert(ds[val_name]), args.max_val, args.seed)
    else:
        val_rows = []
    if test_name is not None:
        test_rows = sample_limit(convert(ds[test_name]), args.max_test, args.seed)
    else:
        test_rows = []

    save_splits(
        Path(args.output_dir),
        {"train": train_rows, "val": val_rows, "test": test_rows},
        {
            "dataset": args.dataset_name,
            "alias": "simplebooks",
            "prompt_chars": prompt_chars,
            "min_total_chars": min_total_chars,
            "seed": args.seed,
        },
    )


def prepare_local(args) -> None:
    src = Path(args.input_jsonl)
    if not src.exists():
        raise FileNotFoundError(src)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "train_prompt_label.jsonl"
    shutil.copyfile(src, dst)
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump({"dataset": "local", "source": str(src)}, f, ensure_ascii=False, indent=2)
    print("train_jsonl:", dst)


def prepare_dataset(args) -> None:
    builders = {
        "simplebooks": build_simplebooks,
        "gsm8k": build_gsm8k,
        "samsum": build_samsum,
        "esnli": build_esnli,
        "local": prepare_local,
    }
    builders[args.dataset](args)
    print("dataset_dir:", Path(args.output_dir).resolve())


def parse_args(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="asset_command", required=True)

    model = sub.add_parser("download-model")
    model.add_argument("--model_id", required=True, help="Model repo id, e.g. Qwen/Qwen2.5-14B.")
    model.add_argument("--output_dir", default="models")
    model.add_argument("--local_name", default="", help="Optional fixed local folder name.")
    model.add_argument("--provider", choices=["hf", "modelscope"], default="hf")

    data = sub.add_parser("prepare-dataset")
    data.add_argument("--dataset", choices=["simplebooks", "gsm8k", "samsum", "esnli", "local"], required=True)
    data.add_argument("--output_dir", default="data")
    data.add_argument("--input_jsonl", default="", help="Required when --dataset local.")
    data.add_argument("--dataset_name", default="liuyanchen1015/VALUE_wikitext103_got")
    data.add_argument("--prompt_chars", type=int, default=0)
    data.add_argument("--min_total_chars", type=int, default=100)
    data.add_argument("--seed", type=int, default=42)
    data.add_argument("--val_size", type=int, default=500)
    data.add_argument("--max_train", type=int, default=0)
    data.add_argument("--max_val", type=int, default=0)
    data.add_argument("--max_test", type=int, default=0)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.asset_command == "download-model":
        download_model(args)
    elif args.asset_command == "prepare-dataset":
        prepare_dataset(args)
    else:
        raise SystemExit(f"Unknown asset command: {args.asset_command}")


if __name__ == "__main__":
    main()
