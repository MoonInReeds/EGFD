# data_math.py
import json
from functools import partial
from datasets import load_dataset






class SFTCollator:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

    def __call__(self, features):
        import torch

        pad_id = self.tok.pad_token_id
        max_len = max(len(f["input_ids"]) for f in features)


        def left_pad(seq, pad_val):
            return [pad_val] * (max_len - len(seq)) + seq

        input_ids = torch.tensor([left_pad(f["input_ids"], pad_id) for f in features], dtype=torch.long)
        labels = torch.tensor([left_pad(f["labels"], -100) for f in features], dtype=torch.long)
        seq_lens = [len(f["input_ids"]) for f in features]
        attention_mask = torch.tensor(
            [[0] * (max_len - l) + [1] * l for l in seq_lens],
            dtype=torch.long
        )

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
