# -*- coding: utf-8 -*-

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time_embed(t: torch.Tensor, m: int = 64, max_period: float = 10000.0) -> torch.Tensor:
    """
    t: [B] in [0,1]
    return: [B, 2m]
    """
    # log-space frequencies
    device = t.device
    half = m
    freqs = torch.exp(
        torch.linspace(math.log(1.0), math.log(max_period), half, device=device, dtype=torch.float32)
    )  # [m]
    x = t.float().unsqueeze(-1) * freqs.unsqueeze(0)  # [B,m]
    return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)  # [B,2m]


class MLPBlock(nn.Module):
    def __init__(self, H: int):
        super().__init__()
        self.ln = nn.LayerNorm(H)
        self.fc1 = nn.Linear(H, 4 * H)
        self.fc2 = nn.Linear(4 * H, H)

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class VFNetFiLMResMLP(nn.Module):
    """
    预测向量场 v = d(logits)/dt
    输入：
      x:        [B, D]    (D=K+1=51, teacher topk rank 对齐)
      t:        [B]
      layer_id: [B] (long)
      history_c:[B, c_dim]   (你的每层最后位置 hidden state)
      layer_emb:[B, 1]       (你要的确定性“层/位置信息”，不训练，只作为输入特征)
    输出：
      v: [B, D]
    """
    def __init__(
        self,
        D: int = 51,
        H: int = 256,
        B_blocks: int = 6,
        n_layers: int = 28,
        c_dim: int = 1536,
        time_m: int = 64,
        layer_emb_dim: int = 64,
        c_proj_dim: int = 256,
    ):
        super().__init__()
        self.D = D
        self.H = H
        self.B_blocks = B_blocks
        self.n_layers = n_layers
        self.c_dim = c_dim

        self.x_in = nn.Linear(D, H)
        self.x_out = nn.Linear(H, D)

        self.c_proj = nn.Linear(c_dim, c_proj_dim)
        self.time_fc = nn.Linear(2 * time_m, H)
        self.layer_embed = nn.Embedding(n_layers, layer_emb_dim)

        # cond = [cp, le, layer_emb(1), te(H)]
        self.cond_fc = nn.Linear(c_proj_dim + layer_emb_dim + 1 + H, H)

        # 给每个 block 生成 gamma/beta: [B_blocks, 2, H]
        self.to_gb = nn.Linear(H, B_blocks * 2 * H)

        self.blocks = nn.ModuleList([MLPBlock(H) for _ in range(B_blocks)])

    def forward(
        self,
        x: torch.Tensor,          # [B,D]
        t: torch.Tensor,          # [B]
        layer_id: torch.Tensor,   # [B] long
        history_c: torch.Tensor,  # [B,c_dim]
        layer_emb: torch.Tensor,  # [B,1]
    ) -> torch.Tensor:
        Bsz, D = x.shape
        assert D == self.D, f"x dim mismatch: got {D}, expect {self.D}"

        # ✅ 统一 dtype：以参数 dtype 为准
        mdtype = self.x_in.weight.dtype
        x = x.to(dtype=mdtype)
        history_c = history_c.to(dtype=mdtype)
        layer_emb = layer_emb.to(dtype=mdtype)
        # layer_id 必须是 long 给 Embedding
        if layer_id.dtype != torch.long:
            layer_id = layer_id.long()

        # ✅ 防止 fp16 输入里已有 inf/-inf/NaN（会直接把 h 变成 inf）
        if mdtype == torch.float16:
            x = torch.nan_to_num(x, nan=0.0, posinf=60000.0, neginf=-60000.0).clamp(-60000.0, 60000.0)
        else:
            x = torch.nan_to_num(x)

        h = self.x_in(x)  # [B,H]

        # time embedding 默认 float32，这里强制转回 mdtype 再进 Linear
        te = sinusoidal_time_embed(t, m=self.time_fc.in_features // 2)  # [B,2m] float32
        te = te.to(dtype=mdtype)
        te = F.gelu(self.time_fc(te))  # [B,H]

        le = self.layer_embed(layer_id)  # [B,layer_emb_dim] mdtype
        cp = F.gelu(self.c_proj(history_c))  # [B,c_proj_dim] mdtype

        cond = torch.cat([cp, le, layer_emb, te], dim=-1)  # 全部 mdtype
        cond = F.gelu(self.cond_fc(cond))  # [B,H]

        gb = self.to_gb(cond).view(Bsz, self.B_blocks, 2, self.H)  # [B,Bb,2,H]
        gammas = gb[:, :, 0, :]
        betas = gb[:, :, 1, :]

        for i, blk in enumerate(self.blocks):
            y = blk.ln(h)
            y = y * (1.0 + gammas[:, i, :]) + betas[:, i, :]
            y = y + blk.mlp(y)
            h = h + y

        v = self.x_out(h)
        return v
