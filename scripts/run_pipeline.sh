#!/usr/bin/env bash
set -euo pipefail

STUDENT_MODEL=${STUDENT_MODEL:-models/student}
WORK_DIR=${WORK_DIR:-outputs/example}
C_DIM=${C_DIM:-1536}

mkdir -p "$WORK_DIR"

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
