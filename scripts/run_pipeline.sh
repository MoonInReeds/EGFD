#!/usr/bin/env bash
set -euo pipefail

TEACHER_MODEL=${TEACHER_MODEL:-models/teacher}
STUDENT_MODEL=${STUDENT_MODEL:-models/student}
TRAIN_JSONL=${TRAIN_JSONL:-data/simplebooks/train_prompt_label.jsonl}
WORK_DIR=${WORK_DIR:-outputs/example}
C_DIM=${C_DIM:-1536}

mkdir -p "$WORK_DIR"

python prepare_vf_data.py \
  --teacher_model_dir "$TEACHER_MODEL" \
  --student_model_dir "$STUDENT_MODEL" \
  --input_jsonl "$TRAIN_JSONL" \
  --output_dir "$WORK_DIR" \
  --topk 50 \
  --max_new_tokens 128 \
  --batch_size 1 \
  --limit 0

python main.py train-vf \
  --train_jsonl "$WORK_DIR/LayerStudentTeacherBucketInput.jsonl" \
  --out_dir "$WORK_DIR/runs_vf" \
  --c_dim "$C_DIM" \
  --D 51 \
  --epochs 1

python main.py train-egfd \
  --model_dir "$STUDENT_MODEL" \
  --input_jsonl "$WORK_DIR/teacher_rollout.jsonl" \
  --vf_ckpt "$WORK_DIR/runs_vf/vfnet_final.pt" \
  --output_dir "$WORK_DIR/soft_flow_kd" \
  --c_dim "$C_DIM" \
  --max_steps 1000
