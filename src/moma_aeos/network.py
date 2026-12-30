"""MOMA-DRL Actor and Critic networks.

Architecture highlights:
  - Post-LayerNorm FiLM preference conditioning (so LayerNorm does not cancel
    out the preference modulation).
  - Linear-complexity multi-head self-attention (O(N D^2)) over candidate targets
    conditioned on the preference embedding.
  - Global cross-attention decoder with satellite dynamic context (t, mem, q_now, f1_now).
  - Dual-head objective compatibility (profit_head, quality_head) linearly
    combined with preference lambda, plus cross-attention compatibility score.
  - Clean flags for component ablations: use_film, use_mhsa, use_global_attn,
    film_before_ln, use_dual_head.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadLinearAttention(nn.Module):
    """Kernelized linear self-attention: phi(Q)(phi(K)^T V) / (phi(Q) sum(phi(K)))."""

    def __init__(self, hidden_dim: int, num_heads: int = 8) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = F.elu(self.W_q(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)) + 1.0
        k = F.elu(self.W_k(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)) + 1.0
        v = self.W_v(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        kv = torch.einsum("bhnd,bhne->bhde", k, v)
        z = torch.einsum("bhnd,bhd->bhn", q, k.sum(dim=2))
        out = torch.einsum("bhnd,bhde->bhne", q, kv) / (z.unsqueeze(-1) + 1e-6)
        out = out.transpose(1, 2).contiguous().view(b, n, self.hidden_dim)
        return self.W_o(out)


class MultiHeadCrossAttention(nn.Module):
    """Single-query multi-head cross-attention: O(N D)."""

    def __init__(self, hidden_dim: int, num_heads: int = 8) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        b, lq, _ = q.shape
        lk = kv.shape[1]
        Q = self.W_q(q).view(b, lq, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(kv).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(kv).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(b, lq, self.hidden_dim)
        return self.W_o(out)


class FiLM(nn.Module):
    """Feature-wise Linear Modulation conditioned on preference vector lambda."""

    def __init__(self, cond_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gamma = nn.Sequential(nn.Linear(cond_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.beta = nn.Sequential(nn.Linear(cond_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        g = self.gamma(cond).unsqueeze(1) + 1.0
        b = self.beta(cond).unsqueeze(1)
        return g * x + b


class ActorNetwork(nn.Module):
    """Shared weight-aware policy network for homogeneous AEOS agents."""

    def __init__(
        self,
        input_dim: int = 10,
        hidden_dim: int = 128,
        num_heads: int = 8,
        use_film: bool = True,
        film_before_ln: bool = False,
        use_mhsa: bool = True,
        use_global_attn: bool = True,
        use_dual_head: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_film = use_film
        self.film_before_ln = film_before_ln
        self.use_mhsa = use_mhsa
        self.use_global_attn = use_global_attn
        self.use_dual_head = use_dual_head

        self.feat_encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.pref_encoder = nn.Sequential(nn.Linear(2, hidden_dim), nn.ReLU())
        self.norm_feat = nn.LayerNorm(hidden_dim)
        self.film = FiLM(2, hidden_dim) if use_film else None

        self.self_attn = MultiHeadLinearAttention(hidden_dim, num_heads) if use_mhsa else None
        self.norm_attn = nn.LayerNorm(hidden_dim)

        self.state_encoder = nn.Sequential(nn.Linear(4, hidden_dim), nn.ReLU())
        self.pref_ctx_encoder = nn.Sequential(nn.Linear(2, hidden_dim), nn.ReLU())
        self.query_proj = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cross_attn = MultiHeadCrossAttention(hidden_dim, num_heads) if use_global_attn else None

        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.profit_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.quality_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.pref_scale = nn.Parameter(torch.tensor(0.5))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        agent_feats: torch.Tensor,   # [B, N+1, F]
        sat_state: torch.Tensor,     # [B, 4]
        preference: torch.Tensor,    # [B, 2]
        mask: Optional[torch.Tensor] = None,  # [B, N+1] bool
    ) -> torch.Tensor:
        h = self.feat_encoder(agent_feats)  # [B, L, D]
        if self.use_film and self.film is not None:
            if self.film_before_ln:
                # Ablation: pre-LN FiLM (demonstrates how LN attenuates preference signal)
                h = self.norm_feat(self.film(h, preference))
            else:
                # Proposed: post-LN FiLM
                h = self.film(self.norm_feat(h), preference)
        else:
            h = self.norm_feat(h)

        p_tok = self.pref_encoder(preference).unsqueeze(1)  # [B, 1, D]
        seq = torch.cat([p_tok, h], dim=1)                  # [B, L+1, D]
        if self.use_mhsa and self.self_attn is not None:
            seq = self.norm_attn(seq + self.self_attn(seq))
        h_pref = seq[:, :1, :]
        h_tgt = seq[:, 1:, :]

        q_ctx = self.query_proj(
            torch.cat([self.state_encoder(sat_state), self.pref_ctx_encoder(preference)], dim=-1)
        ).unsqueeze(1)  # [B, 1, D]

        if self.use_global_attn and self.cross_attn is not None:
            q_out = self.cross_attn(q_ctx, seq)
        else:
            q_out = q_ctx

        base_scores = torch.matmul(q_out, h_tgt.transpose(1, 2)).squeeze(1)
        base_scores = base_scores * self.logit_scale / math.sqrt(self.hidden_dim)

        if self.use_dual_head:
            vp = self.profit_head(h_tgt).squeeze(-1)
            vq = self.quality_head(h_tgt).squeeze(-1)
            w1 = preference[:, :1]
            logits = base_scores + self.pref_scale * (w1 * vp + (1.0 - w1) * vq)
        else:
            logits = base_scores

        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return logits


class CriticNetwork(nn.Module):
    """Centralized value network predicting expected scalarized return per agent/step."""

    def __init__(self, input_dim: int = 10, hidden_dim: int = 128, num_heads: int = 8) -> None:
        super().__init__()
        self.feat_encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.sat_encoder = nn.Sequential(nn.Linear(4, hidden_dim), nn.ReLU())
        self.norm_feat = nn.LayerNorm(hidden_dim)
        self.film = FiLM(2, hidden_dim)
        self.self_attn = MultiHeadLinearAttention(hidden_dim, num_heads)
        self.norm_attn = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(
        self,
        agent_feats: torch.Tensor,   # [B, N+1, F]
        sat_state: torch.Tensor,     # [B, 4]
        preference: torch.Tensor,    # [B, 2]
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.film(self.norm_feat(self.feat_encoder(agent_feats)), preference)
        h = self.norm_attn(h + self.self_attn(h))
        if mask is not None:
            w = mask.float().unsqueeze(-1)
            pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        else:
            pooled = h.mean(dim=1)
        g = torch.cat([pooled, self.sat_encoder(sat_state)], dim=-1)
        return self.head(g).squeeze(-1)  # [B]
