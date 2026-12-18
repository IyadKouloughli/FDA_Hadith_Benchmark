"""Transformer layers and attention mechanisms for ArabicWordBERT."""

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core import config as C
from src.models.embeddings import RelativePositionEmbedding


class DisentangledSelfAttention(nn.Module):
    """DeBERTa-style disentangled self-attention (c2c, c2p, p2c)."""

    def __init__(
        self,
        rel_pos_embed: RelativePositionEmbedding,
        d_model: Optional[int] = None,
        n_heads: Optional[int] = None,
        dropout: Optional[float] = None,
    ):
        super().__init__()
        self.d_model = d_model or C.D_MODEL
        self.n_heads = n_heads or C.N_HEADS
        self.dropout_rate = dropout if dropout is not None else C.DROPOUT

        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.head_dim = self.d_model // self.n_heads
        self.scale = math.sqrt(3 * self.head_dim)
        self.rel_pos_embed = rel_pos_embed

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.o_proj = nn.Linear(self.d_model, self.d_model)

        self.pos_key_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.pos_query_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.dropout = nn.Dropout(self.dropout_rate)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, H, L, d = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * d)

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = hidden.shape

        q = self._split_heads(self.q_proj(hidden))
        k = self._split_heads(self.k_proj(hidden))
        v = self._split_heads(self.v_proj(hidden))

        rel_pos = self.rel_pos_embed(L)
        pk = self.pos_key_proj(rel_pos).view(L, L, self.n_heads, self.head_dim).permute(2, 0, 1, 3)
        pq = self.pos_query_proj(rel_pos).view(L, L, self.n_heads, self.head_dim).permute(2, 0, 1, 3)

        c2c = torch.matmul(q, k.transpose(-2, -1))
        c2p = torch.einsum("bhid,hijd->bhij", q, pk)
        p2c = torch.einsum("hijd,bhjd->bhij", pq, k)
        scores = (c2c + c2p + p2c) / self.scale

        mask = attention_mask.bool().unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min / 2)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v)
        return self.o_proj(self._merge_heads(context))


class DebertaLayer(nn.Module):
    """Pre-LN transformer layer with relative disentangled attention."""

    def __init__(
        self,
        rel_pos_embed: RelativePositionEmbedding,
        d_model: Optional[int] = None,
        d_ff: Optional[int] = None,
        n_heads: Optional[int] = None,
        dropout: Optional[float] = None,
    ):
        super().__init__()
        self.d_model = d_model or C.D_MODEL
        self.d_ff = d_ff or C.D_FF
        self.n_heads = n_heads or C.N_HEADS
        self.dropout_rate = dropout if dropout is not None else C.DROPOUT

        self.attn = DisentangledSelfAttention(
            rel_pos_embed,
            d_model=self.d_model,
            n_heads=self.n_heads,
            dropout=self.dropout_rate,
        )
        self.attn_norm = nn.LayerNorm(self.d_model, eps=1e-7)
        self.ff_norm = nn.LayerNorm(self.d_model, eps=1e-7)
        self.ff1 = nn.Linear(self.d_model, self.d_ff)
        self.ff2 = nn.Linear(self.d_ff, self.d_model)
        self.dropout = nn.Dropout(self.dropout_rate)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.attn_norm(x), attention_mask))
        h = self.ff_norm(x)
        h = F.gelu(self.ff1(h))
        h = self.dropout(self.ff2(h))
        return x + h
