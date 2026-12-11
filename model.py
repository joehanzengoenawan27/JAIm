from typing import Callable, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from diffusion_utils import EDMLoss

ModuleType = Union[str, Callable[..., nn.Module]]

VALID_VARIANTS = ("base", "A", "B", "C", "D")


class SiLU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(x)


class PositionalEmbedding(nn.Module):
    def __init__(self, num_channels: int, max_positions: int = 10000, endpoint: bool = False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x: Tensor) -> Tensor:
        freqs = torch.arange(start=0, end=self.num_channels // 2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x


def reglu(x: Tensor) -> Tensor:
    """The ReGLU activation function from Shazeer (2020)."""
    assert x.shape[-1] % 2 == 0
    a, b = x.chunk(2, dim=-1)
    return a * F.relu(b)


def geglu(x: Tensor) -> Tensor:
    """The GEGLU activation function from Shazeer (2020)."""
    assert x.shape[-1] % 2 == 0
    a, b = x.chunk(2, dim=-1)
    return a * F.gelu(b)


class ReGLU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return reglu(x)


class GEGLU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return geglu(x)


class FourierEmbedding(nn.Module):
    def __init__(self, num_channels: int, scale: float = 16.0):
        super().__init__()
        self.register_buffer("freqs", torch.randn(num_channels // 2) * scale)

    def forward(self, x: Tensor) -> Tensor:
        x = x.ger((2 * np.pi * self.freqs).to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x


class FeatureTokenizer(nn.Module):
    """Per-column Feature Tokenizer adapted from FT-Transformer (Gorishniy et al., 2021).

    Projects each scalar feature x_j into a d_model-dimensional token:
        T_j = x_j * W_j + b_j
    with independent weight W_j and bias b_j per column.
    """

    def __init__(self, d_in: int, d_model: int = 32):
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        bound = d_model ** -0.5
        self.weight = nn.Parameter(torch.empty(d_in, d_model).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(d_in, d_model).uniform_(-bound, bound))

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, d_in] -> tokens: [B, d_in, d_model]
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class SharedTokenizer(nn.Module):
    """Shared linear projection across all columns (used by Variant B: w/o Per-Col Tokenizer)."""

    def __init__(self, d_model: int = 32):
        super().__init__()
        self.linear = nn.Linear(1, d_model)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, d_in] -> [B, d_in, 1] -> [B, d_in, d_model]
        return self.linear(x.unsqueeze(-1))


class MLPDiffusion(nn.Module):
    """Original DiffPuter 5-layer MLP denoiser (Zhang et al., ICLR 2025).

    Used verbatim for Variant `base`.
    """

    def __init__(self, d_in: int, dim_t: int = 512):
        super().__init__()
        self.dim_t = dim_t

        self.proj = nn.Linear(d_in, dim_t)

        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, d_in),
        )

        self.map_noise = PositionalEmbedding(num_channels=dim_t)
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, dim_t),
        )

    def forward(self, x: Tensor, noise_labels: Tensor, class_labels: Optional[Tensor] = None) -> Tensor:
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)  # swap sin/cos
        emb = self.time_embed(emb)

        x = self.proj(x)
        x = x + emb
        return self.mlp(x)

    def get_attn_gate(self) -> Optional[float]:
        return None


class DAttEMDiffusion(nn.Module):
    """Pure-Additive D-AttEM denoiser wrapping DiffPuter's exact 5-layer MLP backbone.

    Variants:
        - 'A' (Feature Tokenizer only): Per-column FeatureTokenizer + time_to_token + Identity + ReZero gate (alpha_init=0.0)
        - 'B' (Attention only):         SharedTokenizer + time_to_token + Pre-Norm MHSA + ReZero gate (alpha_init=0.0)
        - 'C' (D-AttEM_noGate):         Per-column FeatureTokenizer + time_to_token + Pre-Norm MHSA + fixed residual (alpha=1.0)
        - 'D' (D-AttEM Full):           Per-column FeatureTokenizer + time_to_token + Pre-Norm MHSA + ReZero gate (alpha_init=0.0)
    """

    def __init__(
        self,
        d_in: int,
        dim_t: int = 1024,
        variant: str = "D",
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        if variant not in ("A", "B", "C", "D"):
            raise ValueError(f"DAttEMDiffusion supports variants A/B/C/D, got '{variant}'.")

        self.d_in = d_in
        self.dim_t = dim_t
        self.variant = variant
        self.d_model = d_model

        # 1. Exact DiffPuter time embedding & 5-layer MLP backbone (unchanged)
        self.map_noise = PositionalEmbedding(num_channels=dim_t)
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, dim_t),
        )
        self.proj = nn.Linear(d_in, dim_t)
        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, d_in),
        )

        # 2. Input Tokenizer (per-column for A/C/D; shared linear for B)
        if variant == "B":
            self.tokenizer = SharedTokenizer(d_model=d_model)
        else:
            self.tokenizer = FeatureTokenizer(d_in=d_in, d_model=d_model)

        # Time-conditioning projection into token space
        self.time_to_token = nn.Linear(dim_t, d_model)

        # 3. Contextual Interaction Block (Identity for A; Pre-Norm MHSA for B/C/D)
        if variant == "A":
            self.context_block = nn.Identity()
        else:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,  # Pre-LN (Xiong et al., ICML 2020)
            )
            self.context_block = nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers,
                enable_nested_tensor=False,
            )

        # 4. Token-to-scalar projection back to [B, d_in]
        self.out_proj = nn.Linear(d_model, 1)

        # 5. Residual Gate (ReZero alpha_init=0.0 for A/B/D; fixed 1.0 for C)
        self.use_rezero_gate = variant != "C"
        if self.use_rezero_gate:
            self.attn_gate = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("attn_gate", None)

    def forward(self, x: Tensor, noise_labels: Tensor, class_labels: Optional[Tensor] = None) -> Tensor:
        # Shared diffusion time embedding
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)  # swap sin/cos
        emb = self.time_embed(emb)  # [B, dim_t] or [1, dim_t] during E-step

        # Pure-additive contextual branch
        tokens = self.tokenizer(x)  # [B, d_in, d_model]
        emb_tok = self.time_to_token(emb).unsqueeze(1)  # [B or 1, 1, d_model]
        tokens = tokens + emb_tok
        tokens = self.context_block(tokens)  # [B, d_in, d_model]
        delta_x = self.out_proj(tokens).squeeze(-1)  # [B, d_in]

        if self.use_rezero_gate:
            x_fused = x + self.attn_gate * delta_x
        else:
            x_fused = x + delta_x

        # Exact DiffPuter 5-layer MLP core (no extra Pre-SiLU)
        h = self.proj(x_fused)
        h = h + emb
        return self.mlp(h)

    def get_attn_gate(self) -> float:
        if self.use_rezero_gate and self.attn_gate is not None:
            return float(self.attn_gate.detach().cpu().item())
        return 1.0


def build_denoise_fn(
    variant: str,
    d_in: int,
    dim_t: int = 1024,
    d_model: int = 32,
    nhead: int = 4,
    num_layers: int = 2,
    dim_feedforward: int = 64,
    dropout: float = 0.0,
) -> nn.Module:
    """Factory function for the 5 paper-backed ablation variants."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Expected one of {VALID_VARIANTS}.")

    if variant == "base":
        return MLPDiffusion(d_in=d_in, dim_t=dim_t)

    return DAttEMDiffusion(
        d_in=d_in,
        dim_t=dim_t,
        variant=variant,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
    )


class Precond(nn.Module):
    def __init__(
        self,
        denoise_fn: nn.Module,
        hid_dim: int,
        sigma_min: float = 0.0,
        sigma_max: float = float("inf"),
        sigma_data: float = 0.5,
    ):
        super().__init__()
        self.hid_dim = hid_dim
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.denoise_fn_F = denoise_fn

    def forward(self, x: Tensor, sigma: Tensor) -> Tensor:
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1)
        dtype = torch.float32

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4

        x_in = c_in * x
        F_x = self.denoise_fn_F(x_in.to(dtype), c_noise.flatten())

        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    def round_sigma(self, sigma: Union[float, Tensor]) -> Tensor:
        return torch.as_tensor(sigma)


class Model(nn.Module):
    def __init__(
        self,
        denoise_fn: nn.Module,
        hid_dim: int,
        P_mean: float = -1.2,
        P_std: float = 1.2,
        sigma_data: float = 0.5,
        gamma: int = 5,
        opts=None,
        pfgmpp: bool = False,
    ):
        super().__init__()
        self.denoise_fn_D = Precond(denoise_fn, hid_dim)
        self.loss_fn = EDMLoss(P_mean, P_std, sigma_data, hid_dim=hid_dim, gamma=gamma, opts=opts)

    def forward(self, x: Tensor) -> Tensor:
        loss = self.loss_fn(self.denoise_fn_D, x)
        return loss.mean(-1).mean()