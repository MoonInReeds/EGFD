# Endpoint-Guided Trajectory Regularization for Autoregressive Language-Model Distillation
![img.png](assets/img.png)

## Summary

This repository provides the reproduction code for **Endpoint-Guided Trajectory Regularization for Autoregressive Language-Model Distillation**. The workflow trains a lightweight endpoint-guided vector field first, then uses the frozen VFNet checkpoint to guide final student distillation. To reproduce the method, install dependencies, download the teacher and student models, prepare the SimpleBooks data, generate VFNet training data, train VFNet, and finally train the student with EGFD.

## Limitation

Inspired by flow matching, EGFD uses a learned vector field to guide changes in the student's predictions between adjacent layers. The effectiveness of this regularizer therefore depends on how the field is constructed and trained. Different fields can reach the same teacher endpoint while assigning different directions at an intermediate layer. If the learned direction is inaccurate at a layer visited by the student, the regularizer can steer that layer's update away from the teacher distribution.

## 1. Install

```bash
pip install -r requirements.txt
```

## 2. Download Models

Download the teacher:

```bash
python download_model.py \
  --provider hf \
  --model_id Qwen/Qwen2.5-14B \
  --output_dir models \
  --local_name teacher
```

Download the student:

```bash
python download_model.py \
  --provider hf \
  --model_id Qwen/Qwen2.5-1.5B \
  --output_dir models \
  --local_name student
```

`--provider hf` can be replaced with `--provider modelscope`.

## 3. Prepare Data

Prepare the SimpleBooks data:

```bash
python prepare_dataset.py \
  --dataset simplebooks \
  --output_dir data/simplebooks
```

Expected files:

```text
data/simplebooks/train_prompt_label.jsonl
data/simplebooks/val_prompt_label.jsonl
data/simplebooks/test_prompt_label.jsonl
```

## 4. Prepare VFNet Data

Generate teacher outputs and bucketed student layer states:

```bash
python prepare_vf_data.py \
  --teacher_model_dir models/teacher \
  --student_model_dir models/student \
  --input_jsonl data/simplebooks/train_prompt_label.jsonl \
  --output_dir outputs \
  --topk 50 \
  --max_new_tokens 512
```

Expected files:

```text
outputs/teacher_rollout.jsonl
outputs/LayerStudentTeacherBucketInput.jsonl
outputs/logits_dir_bucket/*.pt
```

## 5. Train VFNet

For Qwen2.5-1.5B, the student hidden size is `1536`. With `topk=50`, use `D=51`.

```bash
python main.py train-vf \
  --train_jsonl outputs/LayerStudentTeacherBucketInput.jsonl \
  --out_dir outputs/runs_vf \
  --c_dim 1536 \
  --D 51
```

The default VF backbone is a Transformer encoder (width 256, 6 blocks, 4 attention
heads). Each example supplies four tokens representing its logits, time, layer
and history. The logits token predicts the velocity in all `D` buckets.
Use `--vf_arch mlp` for the original FiLM residual MLP (width 2048 by default).
Override the width and depth with `--H` and `--B_blocks`. For the Transformer,
`--H` must be divisible by `--n_heads`. Student training reads the architecture
from the VF checkpoint. Earlier checkpoints load as MLPs.

Expected checkpoint:

```text
outputs/runs_vf/vfnet_final.pt
```

## 6. Train the Student

Train the final student with the frozen VFNet checkpoint:

```bash
python main.py train-egfd \
  --model_dir models/student \
  --input_jsonl outputs/teacher_rollout.jsonl \
  --vf_ckpt outputs/runs_vf/vfnet_final.pt \
  --output_dir outputs/flow_kd \
  --c_dim 1536
```

Outputs are saved to:

```text
outputs/flow_kd/
```
