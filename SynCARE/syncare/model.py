"""
Treatment-aware token denoiser of SynCARE Stage 1 and its diffusion process.

Every token = value projection + variable embedding + type embedding + role
embedding, plus a shared context (diffusion step + subtype conditioning):

  * ROLE embedding: 0 = target (noised, denoised by the model),
                    1 = context (clean, held fixed);
    one network learns the joint law p(x, a, T, delta | c) (all tokens are
    targets) and the outcome law p(T, delta | x, a, c) (covariates and
    treatment as context) with the same weights;
  * per-row key-padding masks, used for feature dropout on joint rows;
  * two arm-specific Cox heads eta_0(x), eta_1(x) read from a covariate-only
    pass of the same encoder on noised covariates, so they learn prognosis
    under each treatment without seeing time or event.

Diffusion: DDPM with a cosine noise schedule (Nichol & Dhariwal, 2021); the
sampler clamps context tokens at every reverse step.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .schema import N_TYPES

ROLE_TARGET, ROLE_CONTEXT = 0, 1


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of the diffusion step."""
    half = dim // 2
    freqs = torch.exp(-np.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class CosineDiffusion:
    """DDPM forward process with the cosine schedule:
    alpha_bar(t) = cos^2(((t / T + s) / (1 + s)) * pi / 2), s = 0.008."""

    def __init__(self, n_steps: int = 200, device="cpu"):
        self.T = int(n_steps)
        s = 0.008
        u = torch.arange(self.T + 1, dtype=torch.float64) / self.T
        ab = torch.cos(((u + s) / (1 + s)) * np.pi / 2) ** 2
        ab = ab / ab[0]
        self.betas = torch.clip(1 - ab[1:] / ab[:-1], 0, 0.999).float().to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cum = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0, t, noise):
        a = self.alphas_cum[t][:, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise


class SynCAREDenoiser(nn.Module):
    def __init__(self, n_tokens: int, d_model: int = 64, n_layers: int = 3, n_heads: int = 4,
                 cond_dim: int = 16, max_subtypes: int = 6, n_types: int = N_TYPES):
        super().__init__()
        self.d_model = d_model
        self.var_emb = nn.Embedding(n_tokens, d_model)
        self.type_emb = nn.Embedding(n_types, d_model)
        self.role_emb = nn.Embedding(2, d_model)
        self.value_proj = nn.Linear(1, d_model)
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        # cond = spectral position + subtype one-hot + [censoring rate, log(1 + T_max)]
        self.cond_mlp = nn.Sequential(nn.Linear(cond_dim + max_subtypes + 2, d_model), nn.SiLU(),
                                      nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                                           dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        # arm-specific Cox heads: column 0 -> eta_0(x), column 1 -> eta_1(x)
        self.risk_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2),
                                       nn.SiLU(), nn.Linear(d_model // 2, 2))

    def _encode(self, x, var_ids, types, roles, t, cond, pad=None):
        """x (B,L) ; var_ids, types (L,) ; roles (B,L) ; t (B,) ; cond (B,C) ; pad (B,L) bool."""
        h = self.value_proj(x.unsqueeze(-1))
        h = h + self.var_emb(var_ids)[None] + self.type_emb(types)[None] + self.role_emb(roles)
        ctx = self.t_mlp(timestep_embedding(t, self.d_model)) + self.cond_mlp(cond)
        h = h + ctx[:, None, :]
        return self.encoder(h, src_key_padding_mask=pad)

    def forward(self, x, var_ids, types, roles, t, cond, pad=None):
        """Predicted noise for every token, (B, L)."""
        return self.out(self._encode(x, var_ids, types, roles, t, cond, pad)).squeeze(-1)

    def risk(self, x_cov, var_ids_cov, types_cov, t, cond):
        """Arm-specific Cox log-risks (B, 2) from a covariate-only pass.  The covariates
        are noised to diffusion step t, which keeps the heads from memorising training
        patients; no time or event token is present, so the heads cannot read the
        outcome."""
        B, L = x_cov.shape
        roles = torch.full((B, L), ROLE_TARGET, dtype=torch.long, device=x_cov.device)
        h = self._encode(x_cov, var_ids_cov, types_cov, roles, t, cond)
        return self.risk_head(h.mean(1))


def weighted_cox_loss(risk: torch.Tensor, time: np.ndarray, event: np.ndarray,
                      weight: np.ndarray) -> torch.Tensor:
    """Weighted negative Cox partial log-likelihood with Breslow ties:
        - sum_i w_i d_i [eta_i - log sum_{j: t_j >= t_i} w_j exp(eta_j)] / sum_i w_i d_i
    `risk` is a torch tensor; time, event and weight are numpy arrays."""
    order = np.argsort(-time, kind="stable")
    ts = time[order]
    _, inv, counts = np.unique(-ts, return_inverse=True, return_counts=True)
    last = (np.cumsum(counts) - 1)[inv]                 # last row of each tie group
    dev = risk.device
    o = torch.as_tensor(order, device=dev)
    r = risk[o]
    w = torch.as_tensor(weight[order], dtype=risk.dtype, device=dev)
    d = torch.as_tensor(event[order], dtype=risk.dtype, device=dev)
    log_cum = torch.logcumsumexp(r + torch.log(w.clamp_min(1e-12)), dim=0)
    log_cum = log_cum[torch.as_tensor(last, device=dev)]
    num = (w * d * (r - log_cum)).sum()
    return -num / (w * d).sum().clamp_min(1e-8)


@torch.no_grad()
def sample_with_context(model, diffusion, n_tokens, var_ids, types, cond, context=None,
                        ctx_mask=None, guidance: float = 1.0, device="cpu"):
    """Reverse DDPM (CosineDiffusion).  Tokens with ctx_mask=True are clamped to
    `context` at every step and carry the context role; the rest are generated.
    Returns the denoised token matrix (B, L) on the CPU."""
    B = cond.shape[0]
    x = torch.randn((B, n_tokens), device=device)
    if ctx_mask is None:
        ctx_mask = torch.zeros((B, n_tokens), dtype=torch.bool, device=device)
        context = torch.zeros((B, n_tokens), device=device)
    roles = ctx_mask.long()
    null = torch.zeros_like(cond)
    for i in reversed(range(diffusion.T)):
        x = torch.where(ctx_mask, context, x)
        t = torch.full((B,), i, device=device, dtype=torch.long)
        eps = model(x, var_ids, types, roles, t, cond)
        if guidance != 1.0:
            eps_u = model(x, var_ids, types, roles, t, null)
            eps = eps_u + guidance * (eps - eps_u)
        a_t, ac_t = diffusion.alphas[i], diffusion.alphas_cum[i]
        mean = (x - (1 - a_t) / (1 - ac_t).sqrt() * eps) / a_t.sqrt()
        x = mean + diffusion.betas[i].sqrt() * torch.randn_like(x) if i > 0 else mean
    x = torch.where(ctx_mask, context, x)
    return x.cpu()
