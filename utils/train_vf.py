# train_vf.py
# -*- coding: utf-8 -*-

import argparse
import json
import os
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

from VF_Network import build_vf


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


class BucketPTDataset(Dataset):
    """
    jsonl 里需要有:
      - small_layer_bucket_path: 指向 .pt
    .pt 需要有 keys:
      cand_ids: [L,K]
      student_layer_logits_bucketed: [L,n_layers,D]
      history_c: [L,n_layers,c_dim]
      layer_emb: [L,n_layers,1]
      teacher_logits_bucketed: [L,D]
    """
    def __init__(self, jsonl_path: str, limit: int = 0):
        self.rows = load_jsonl(jsonl_path, limit=limit)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]

        # ---- debug: 打印字段 ----
        if "small_layer_bucket_path" not in r:
            print("\n[KeyError DEBUG]")
            print("idx =", idx)
            print("available keys =", list(r.keys()))
            print("row =", r)  # 一整行也打印出来
            raise KeyError("missing 'small_layer_bucket_path' in jsonl row")

        pt_path = r["small_layer_bucket_path"]
        # print("loading:", pt_path)
        obj = torch.load(pt_path, map_location="cpu")
        obj["_pt_path"] = pt_path
        return obj


def alpha_weight(layer_id: torch.Tensor, L: int, beta: float, max_w: float = 50.0) -> torch.Tensor:
    num = (layer_id.float() + 1.0)
    den = (L - (layer_id.float() + 1.0)).clamp_min(1.0)
    w = (num / den).pow(beta)
    return w.clamp_max(max_w)



def kl_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """
    KL(softmax(p) || softmax(q))
    p_logits: [N,D]
    q_logits: [N,D]
    return: [N]
    """
    logp = F.log_softmax(p_logits, dim=-1)
    p = logp.exp()
    logq = F.log_softmax(q_logits, dim=-1)
    return torch.sum(p * (logp - logq), dim=-1)


def euler_integrate_to_1(net, x, t0, layer_id, history_c, layer_emb, N: int = 4):
    """
    向量化欧拉：从 t0 -> 1
      x: [B,D]
      t0:[B]
    """
    t = t0
    dt = (1.0 - t0) / float(N)  # [B]
    for _ in range(N):
        v = net(x, t, layer_id, history_c, layer_emb)   # [B,D]
        x = x + dt.unsqueeze(-1) * v
        t = t + dt
    return x

def train_step_one_sample(
    net: torch.nn.Module,
    sample: Dict[str, Any],
    step_idx: int,
    n_t: int,
    n_euler: int,
    beta: float,
    device: str,
    dtype: torch.dtype,
    eps_t: float = 1e-5,
) -> torch.Tensor:
    """
    单个样本：固定某个 step，所有层作为起点；
    每层采样 n_t 个“起点” t0 ~ U(layer/L, 1-eps)；
    然后对每个 (layer, t0) 用 n_euler 步“等间隔 dt”的欧拉积分到 t=1；
    最后做 KL + alpha 权重聚合。
    """
    # --- load tensors ---
    S = sample["student_layer_logits_bucketed"]  # [L_steps, n_layers, D]
    T = sample["teacher_logits_bucketed"]        # [L_steps, D]
    C = sample["history_c"]                      # [L_steps, n_layers, c_dim]
    E = sample["layer_emb"]                      # [L_steps, n_layers, 1]

    S = S.to(device=device, dtype=dtype)
    T = T.to(device=device, dtype=dtype)
    C = C.to(device=device, dtype=dtype)
    E = E.to(device=device, dtype=dtype)

    L_steps, n_layers, D = S.shape
    assert 0 <= step_idx < L_steps, f"step_idx {step_idx} out of range 0..{L_steps-1}"

    teacher = T[step_idx]            # [D]
    student_layers = S[step_idx]     # [n_layers, D]
    hist_layers = C[step_idx]        # [n_layers, c_dim]
    lemb_layers = E[step_idx]        # [n_layers, 1]

    # --- per-layer begin time ---
    layer_ids = torch.arange(n_layers, device=device, dtype=torch.long)  # [n_layers]
    t_min = (layer_ids.float() / float(n_layers)).clamp(0.0, 1.0 - eps_t)  # [n_layers]

    # --- sample ONLY the start time t0 ---
    # t0: [n_layers, n_t]
    u = torch.rand((n_layers, n_t), device=device, dtype=torch.float32)
    t0 = t_min[:, None] + u * (1.0 - t_min[:, None] - eps_t)
    t0 = t0.clamp(0.0, 1.0 - eps_t)

    # --- build x(t0) = (1-t0)*S + t0*T ---
    # x0: [n_layers, n_t, D]
    # x0 = (1.0 - t0[..., None]) * student_layers[:, None, :] + t0[..., None] * teacher[None, None, :]
    model_dtype = next(net.parameters()).dtype
    t0_mix = t0.to(dtype=model_dtype)  # [n_layers, n_t]

    x0 = (1.0 - t0_mix[..., None]) * student_layers[:, None, :] \
         + t0_mix[..., None] * teacher[None, None, :]
    # --- flatten to batch ---
    B = n_layers * n_t
    x = x0.reshape(B, D)                 # [B, D]
    t = t0.reshape(B)                    # [B] float32

    layer_id_flat = layer_ids[:, None].expand(n_layers, n_t).reshape(B)  # [B]
    hist_flat = hist_layers[:, None, :].expand(n_layers, n_t, hist_layers.size(-1)).reshape(B, -1)  # [B, c_dim]
    lemb_flat = lemb_layers[:, None, :].expand(n_layers, n_t, 1).reshape(B, 1)  # [B, 1]

    # --- uniform-gap Euler: dt is fixed per trajectory from t0->1 ---
    # dt: [B]
    t = t0.reshape(B).to(torch.float32)  # [B] float32
    dt = ((1.0 - t) / float(n_euler)).clamp_min(0.0)  # [B] float32

    for _ in range(n_euler):
        model_dtype = next(net.parameters()).dtype

        # ✅ 所有浮点输入统一到 model_dtype
        x_in = x.to(dtype=model_dtype)
        hist_in = hist_flat.to(dtype=model_dtype)
        lemb_in = lemb_flat.to(dtype=model_dtype)
        t_in = t.to(dtype=model_dtype)

        v = net(x_in, t_in, layer_id_flat, hist_in, lemb_in)  # v: model_dtype

        # ✅ dt 也对齐，避免更新把 x 抬升成 float32
        x = x_in + dt.to(dtype=model_dtype)[:, None] * v
        t = (t + dt).clamp(0.0, 1.0 - eps_t)  # t 继续保留 float32

    x1_hat = x  # [B, D]

    # --- KL(teacher || predicted endpoint) ---
    teacher_rep = teacher.view(1, D).expand(B, D)  # [B, D]
    loss_each = kl_logits(teacher_rep.float(), x1_hat.float())  # [B]

    # --- alpha weighting by layer_id ---
    a = alpha_weight(layer_id_flat, n_layers, beta=beta)  # [B]
    loss = (a * loss_each).sum() / (a.sum().clamp_min(1e-9))
    return loss

def train_step_one_sample_all_steps(
    net: torch.nn.Module,
    sample: Dict[str, Any],
    n_t: int,
    n_euler: int,
    beta: float,
    device: str,
    eps_t: float = 1e-5,
    clamp_x: float = 50.0,     # 防止积分把 x 推爆；可调 30~100
    chunk_B: int = 8192,       # B 很大时分块，省显存
) -> torch.Tensor:

    # --- load tensors (先别全搬上GPU，按 step 搬，省显存也更稳) ---
    S = sample["student_layer_logits_bucketed"]  # [L_steps, n_layers, D]
    T = sample["teacher_logits_bucketed"]        # [L_steps, D]
    C = sample["history_c"]                      # [L_steps, n_layers, c_dim]
    E = sample["layer_emb"]                      # [L_steps, n_layers, 1]

    L_steps, n_layers, D = S.shape
    layer_ids = torch.arange(n_layers, device=device, dtype=torch.long)  # [n_layers]
    t_min = (layer_ids.float() / float(n_layers)).clamp(0.0, 1.0 - eps_t)

    model_dtype = next(net.parameters()).dtype

    loss_sum = 0.0
    for step_idx in range(L_steps):
        # --- 只取当前 step 的切片再搬到 GPU ---
        teacher = T[step_idx].to(device=device, dtype=model_dtype)                 # [D]
        student_layers = S[step_idx].to(device=device, dtype=model_dtype)          # [n_layers, D]
        hist_layers = C[step_idx].to(device=device, dtype=model_dtype)             # [n_layers, c_dim]
        lemb_layers = E[step_idx].to(device=device, dtype=model_dtype)             # [n_layers, 1]

        # ✅ 把 history 也做数值清洗（很关键）
        hist_layers = torch.nan_to_num(hist_layers, nan=0.0, posinf=clamp_x, neginf=-clamp_x).clamp(-clamp_x, clamp_x)
        student_layers = torch.nan_to_num(student_layers, nan=0.0, posinf=clamp_x, neginf=-clamp_x).clamp(-clamp_x, clamp_x)
        teacher = torch.nan_to_num(teacher, nan=0.0, posinf=clamp_x, neginf=-clamp_x).clamp(-clamp_x, clamp_x)

        # --- sample start times ---
        u = torch.rand((n_layers, n_t), device=device, dtype=torch.float32)
        t0 = t_min[:, None] + u * (1.0 - t_min[:, None] - eps_t)
        t0 = t0.clamp(0.0, 1.0 - eps_t)
        t0_mix = t0.to(dtype=model_dtype)

        # --- x(t0) ---
        x0 = (1.0 - t0_mix[..., None]) * student_layers[:, None, :] + t0_mix[..., None] * teacher[None, None, :]
        B = n_layers * n_t
        x = x0.reshape(B, D)                        # model_dtype
        t = t0.reshape(B).to(torch.float32)         # float32
        dt = ((1.0 - t) / float(n_euler)).clamp_min(0.0)  # float32

        layer_id_flat = layer_ids[:, None].expand(n_layers, n_t).reshape(B)
        hist_flat = hist_layers[:, None, :].expand(n_layers, n_t, hist_layers.size(-1)).reshape(B, -1)
        lemb_flat = lemb_layers[:, None, :].expand(n_layers, n_t, 1).reshape(B, 1)

        # --- Euler integration (可分块，避免一次性 B 太大) ---
        for _ in range(n_euler):
            model_dtype = next(net.parameters()).dtype

            x_chunks = []
            for b0 in range(0, B, chunk_B):
                b1 = min(B, b0 + chunk_B)

                x_in = x[b0:b1]  # view OK（只读）
                hist_in = hist_flat[b0:b1].to(model_dtype)
                lemb_in = lemb_flat[b0:b1].to(model_dtype)
                t_in = t[b0:b1].to(model_dtype)

                v = net(x_in, t_in, layer_id_flat[b0:b1], hist_in, lemb_in)

                # 建议：v 做一下保护（非 inplace）
                v = torch.nan_to_num(v, nan=0.0, posinf=clamp_x, neginf=-clamp_x).clamp(-clamp_x, clamp_x)

                x_next = x_in + dt[b0:b1].to(model_dtype)[:, None] * v  # ✅ out-of-place
                x_chunks.append(x_next)

            x = torch.cat(x_chunks, dim=0)  # ✅ out-of-place
            x = torch.nan_to_num(x, nan=0.0, posinf=clamp_x, neginf=-clamp_x).clamp(-clamp_x, clamp_x)

            t = (t + dt).clamp(0.0, 1.0 - eps_t)

        x1_hat = x  # [B, D] model_dtype

        # --- KL(teacher || predicted endpoint) ---
        teacher_rep = teacher.view(1, D).expand(B, D)
        loss_each = kl_logits(teacher_rep.float(), x1_hat.float())  # [B] float32

        # --- alpha weighting ---
        a = alpha_weight(layer_id_flat, n_layers, beta=beta).to(loss_each.dtype)
        loss_step = (a * loss_each).sum() / (a.sum().clamp_min(1e-9))

        loss_sum = loss_sum + loss_step

    return loss_sum / float(L_steps)
def main():
    ap = argparse.ArgumentParser()

    # model_path = "/path/to/student"
    model_space = "qwen"  # llama gemma qwen
    datasets = "simplebooks" # spider Sumsam wikitext lambada ptb  babylm10m poetry minipile bookcorpusopen simplebooks  arc_challenge gsm8k  translate e_snli aqua_rat
    model_name = "1.5B"  # 0.5B 1.5B 3B 7B

    ap.add_argument("--c_dim", type=int, default=1536) # llama 2048   gemma 2304   1.5Bqwen 1536  3Bqwen 2048  7Bqwen 3584  0.5B 896

    ap.add_argument("--train_jsonl", type=str, default=f"out/{model_space}/{datasets}/LayerStudentTeacherBucketInput.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default=f"runs_vf/{model_space}/{datasets}/100")
    ap.add_argument("--device", type=str, default="cuda")

    # sampling / integration
    # ap.add_argument("--step_idx", type=int, default=1, help="固定用哪个 step 训练（先按你说的 step=1）")
    ap.add_argument("--n_t", type=int, default=2, help="每层采样多少个 t")
    ap.add_argument("--n_euler", type=int, default=2, help="欧拉步数")
    ap.add_argument("--beta", type=float, default=1.0)

    # model dims
    ap.add_argument("--D", type=int, default=101)
    ap.add_argument("--vf_arch", choices=["transformer", "mlp"], default="transformer")
    ap.add_argument("--H", type=int, help="Hidden width (Transformer: 256, MLP: 2048)")
    ap.add_argument("--n_heads", type=int, default=4, help="Transformer attention heads")
    ap.add_argument("--B_blocks", type=int, default=6)
    ap.add_argument("--n_layers", type=int, default=0, help="0=auto infer from dataset")

    # train
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="bf16")
    ap.add_argument("--log_every", type=int, default=20)

    ap.add_argument("--train_all_steps", type=int, default=1, help="1=每个样本训练所有 steps；0=每次随机抽 steps")
    ap.add_argument("--steps_per_sample", type=int, default=4, help="train_all_steps=0 时，每个样本抽多少个 step")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--clamp_x", type=float, default=50.0, help="数值保护：clamp x/v/history")
    ap.add_argument("--grad_accum", type=int, default=8, help="batch = batch_size * grad_accum")

    args = ap.parse_args()
    if args.H is None:
        args.H = 256 if args.vf_arch == "transformer" else 2048

    os.makedirs(args.out_dir, exist_ok=True)

    dtype_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    dtype = dtype_map[args.dtype]
    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == torch.float16))

    ds = BucketPTDataset(args.train_jsonl, limit=args.limit)
    dl = DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)

    ## modify
    first = ds[0]

    real_n_layers = first["student_layer_logits_bucketed"].shape[1]
    real_c_dim = first["history_c"].shape[-1]
    real_D = first["teacher_logits_bucketed"].shape[-1]

    n_layers_for_model = args.n_layers if args.n_layers > 0 else real_n_layers
    print(n_layers_for_model)

    assert n_layers_for_model == real_n_layers, \
        f"n_layers mismatch: args={n_layers_for_model}, data={real_n_layers}"

    assert args.c_dim == real_c_dim, \
        f"c_dim mismatch: args.c_dim={args.c_dim}, data={real_c_dim}"

    assert args.D == real_D, \
        f"D mismatch: args.D={args.D}, data={real_D}"
    ##



    args.n_layers = n_layers_for_model  # Save the resolved layer count in the checkpoint.
    net = build_vf(
        vf_arch=args.vf_arch,
        n_heads=args.n_heads,
        D=args.D,
        H=args.H,
        B_blocks=args.B_blocks,
        n_layers=n_layers_for_model,
        c_dim=args.c_dim,
    ).to(device=args.device, dtype=dtype)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)

    net.train()
    step = 0
    micro_step = 0  # 每个batch计数（micro step）
    opt_step = 0  # 真正 optimizer.step 的次数
    opt.zero_grad(set_to_none=True)
    for ep in range(args.epochs):
        pbar = tqdm(dl, desc=f"epoch {ep + 1}/{args.epochs}")
        for batch in pbar:
            # 你原来这个解包保持不动（batch_size=1）
            sample = {}
            for k, v in batch.items():
                if k == "_pt_path":
                    sample[k] = v[0]
                elif torch.is_tensor(v):
                    sample[k] = v[0]
                else:
                    sample[k] = v

            use_amp = (dtype in [torch.float16, torch.bfloat16])
            amp_dtype = torch.float16 if dtype == torch.float16 else torch.bfloat16

            # forward
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                if args.train_all_steps == 1:
                    loss = train_step_one_sample_all_steps(
                        net=net,
                        sample=sample,
                        n_t=args.n_t,
                        n_euler=args.n_euler,
                        beta=args.beta,
                        device=args.device,
                        eps_t=1e-5,
                        clamp_x=args.clamp_x,
                    )
                else:
                    # 这里你如果要随机抽 steps，请确保你调用的是 multi_steps 版本
                    loss = train_step_one_sample(
                        net=net,
                        sample=sample,
                        steps_per_sample=args.steps_per_sample,
                        n_t=args.n_t,
                        n_euler=args.n_euler,
                        beta=args.beta,
                        device=args.device,
                        dtype=dtype,
                        clamp_x=args.clamp_x,
                    )

            # ✅ 梯度累积：loss 要除以 grad_accum（保证等价大batch）
            loss_to_back = loss / float(args.grad_accum)

            # backward（累积梯度，不 step）
            if scaler.is_enabled():
                scaler.scale(loss_to_back).backward()
            else:
                loss_to_back.backward()

            micro_step += 1

            # 每 grad_accum 次 micro step 做一次真正更新
            if micro_step % args.grad_accum == 0:
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
                    opt.step()

                opt.zero_grad(set_to_none=True)
                opt_step += 1

                # 进度条显示（显示当前 micro loss；也可以显示 opt_step）
                pbar.set_postfix(loss=float(loss.item()), opt_step=opt_step)

                # ✅ ckpt 按 optimizer step 保存（更合理）
                if opt_step % args.log_every == 0:
                    ckpt = os.path.join(args.out_dir, f"ckpt_optstep{opt_step}.pt")
                    torch.save({"micro_step": micro_step, "opt_step": opt_step,
                                "state_dict": net.state_dict(), "args": vars(args)}, ckpt)
            else:
                # 还没到更新点，也更新一下进度条
                pbar.set_postfix(loss=float(loss.item()), opt_step=opt_step)

        # ✅ 每个 epoch 结束，如果还有没 step 的残余梯度，把它 step 掉
        if micro_step % args.grad_accum != 0:
            if scaler.is_enabled():
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
                opt.step()

            opt.zero_grad(set_to_none=True)
            opt_step += 1

            ckpt = os.path.join(args.out_dir, f"ckpt_optstep{opt_step}_epoch{ep + 1}_tail.pt")
            torch.save({"micro_step": micro_step, "opt_step": opt_step,
                        "state_dict": net.state_dict(), "args": vars(args)}, ckpt)

    final_path = os.path.join(args.out_dir, "vfnet_final.pt")
    torch.save({"step": step, "state_dict": net.state_dict(), "args": vars(args)}, final_path)
    print("saved:", final_path)


if __name__ == "__main__":
    main()


# readlink -f ../../cuda-12.1
# ls -l ../../cuda-12.1/bin/nvcc
# export CUDA_HOME=$(readlink -f ../../cuda-12.1)
# export PATH=$CUDA_HOME/bin:$PATH
# export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# mkdir -p logs
# LOG="logs/trainVF_wiki_$(date +%Y%m%d_%H%M%S).log"
# nohup bash -c "PYTHONUNBUFFERED=1 python main.py train-vf 2>&1 | tee -a $LOG" >/dev/null 2>&1 &
# echo "PID=$!  LOG=$LOG"
