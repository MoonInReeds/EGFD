from .VFnet import VFNetFiLMResMLP
from .transformer import VFNetTransformer


def build_vf(*, vf_arch="transformer", n_heads=4, **dims):
    if vf_arch == "transformer":
        return VFNetTransformer(n_heads=n_heads, **dims)
    if vf_arch == "mlp":
        return VFNetFiLMResMLP(**dims)
    raise ValueError(f"Unknown VF architecture: {vf_arch}")
