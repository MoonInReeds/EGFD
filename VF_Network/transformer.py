import torch
from torch import nn

from .VFnet import sinusoidal_time_embed


class VFNetTransformer(nn.Module):
    """Attend over logits, time, layer and history tokens for each VF evaluation."""

    def __init__(self, D, H, B_blocks, n_layers, c_dim, n_heads=4):
        super().__init__()
        if n_heads <= 0 or H <= 0 or H % n_heads:
            raise ValueError("Transformer width H must be positive and divisible by n_heads")
        if B_blocks < 1:
            raise ValueError("Transformer requires at least one block")
        self.x_in = nn.Linear(D, H)
        self.time_in = nn.Linear(128, H)
        self.layer_id_embed = nn.Embedding(n_layers, H)
        self.layer_position = nn.Linear(1, H)
        self.history_in = nn.Linear(c_dim, H)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=H, nhead=n_heads, dim_feedforward=4 * H,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(B_blocks)
        )
        self.norm = nn.LayerNorm(H)
        self.x_out = nn.Linear(H, D)

    def forward(self, x, t, layer_id, history_c, layer_emb):
        dtype = self.x_in.weight.dtype
        x = torch.nan_to_num(x.to(dtype), nan=0.0, posinf=60000.0, neginf=-60000.0)
        time = sinusoidal_time_embed(t).to(dtype)
        layer = self.layer_id_embed(layer_id.long()) + self.layer_position(layer_emb.to(dtype))
        tokens = torch.stack(
            (self.x_in(x), self.time_in(time), layer, self.history_in(history_c.to(dtype))),
            dim=1,
        )
        for block in self.blocks:
            tokens = block(tokens)
        return self.x_out(self.norm(tokens[:, 0]))
