"""Embedding and fusion layers for ArabicWordBERT FDA-MLM Position-Aware Concat Projection.

Features:
  - SharedEmbedding for surface tokens and diacritic symbols.
  - WordBERTEmbedding with within-token character position-aware pooling
    coupled via non-linear MLP (diac_pos_mlp), zero-leakage padding mask,
    and ConcatProjectionFusion (concatenating e_word and e_diacs followed by linear projection).
  - RelativePositionEmbedding for DeBERTa disentangled self-attention.
"""

import json
import math
import os
from typing import Optional

import torch
import torch.nn as nn

from src.core import config as C


def resolve_max_chars_per_token(tokenizer_path: Optional[str] = None) -> int:
    """Compute maximum character length of any subword token from vocabulary,
    bounded below by MAX_DIACS_PER_TOKEN.
    """
    path = tokenizer_path or C.UNIFIED_TOKENIZER_PATH
    max_len = 11
    candidates = [
        path,
        os.path.join(C.BASE_DIR, "tokenizer", "unified_tokenizer_bpe.json"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                vocab = data.get("model", {}).get("vocab", {})
                if vocab:
                    specials = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[MASK_DIAC]", "[SPACE]"}
                    lengths = [
                        len(tok)
                        for tok in vocab.keys()
                        if tok not in specials and not (tok.startswith("[") and tok.endswith("]"))
                    ]
                    if lengths:
                        max_len = max(lengths)
                        break
            except Exception:
                pass
    return max(max_len, getattr(C, "MAX_DIACS_PER_TOKEN", 16))


class SharedEmbedding(nn.Module):
    """Unified embedding table for surface tokens and diacritic symbols."""

    def __init__(self, vocab_size: Optional[int] = None, d_model: Optional[int] = None):
        super().__init__()
        self.vocab_size = vocab_size or C.VOCAB_SIZE
        self.d_model = d_model or C.D_MODEL
        self.embedding = nn.Embedding(self.vocab_size, self.d_model, padding_idx=C.PAD_ID)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(ids)


class ConcatProjectionFusion(nn.Module):
    """Fuse surface and summed-diacritic embeddings via concatenation and linear projection."""

    def __init__(self, d_model: Optional[int] = None, dropout: Optional[float] = None):
        super().__init__()
        self.d_model = d_model or C.D_MODEL
        self.dropout_p = dropout if dropout is not None else C.DROPOUT

        self.proj = nn.Linear(self.d_model * 2, self.d_model)
        self.layer_norm = nn.LayerNorm(self.d_model, eps=1e-7)
        self.dropout = nn.Dropout(self.dropout_p)

    def forward(self, e_word: torch.Tensor, e_diacs: torch.Tensor) -> torch.Tensor:
        # e_word: [B, L, D_MODEL], e_diacs: [B, L, D_MODEL]
        combined = torch.cat([e_word, e_diacs], dim=-1)  # [B, L, 2 * D_MODEL]
        x = self.proj(combined)                           # [B, L, D_MODEL]
        return self.dropout(self.layer_norm(x))


class WordBERTEmbedding(nn.Module):
    """Builds fused input embeddings from token_ids and token_diacs with
    within-token position-aware pooling and concat-linear projection fusion.
    """

    def __init__(
        self,
        shared_embedding: SharedEmbedding,
        d_model: Optional[int] = None,
        dropout: Optional[float] = None,
        max_chars_per_token: Optional[int] = None,
    ):
        super().__init__()
        self.shared = shared_embedding
        self.d_model = d_model or C.D_MODEL
        self.dropout_p = dropout if dropout is not None else C.DROPOUT
        self.max_chars = (
            max_chars_per_token
            if max_chars_per_token is not None
            else resolve_max_chars_per_token()
        )
        self.char_pos_embed = nn.Embedding(self.max_chars, self.d_model)
        self.diac_pos_mlp = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.fusion = ConcatProjectionFusion(d_model=self.d_model, dropout=self.dropout_p)

        # Small-scale initialization (std=0.02) consistent with transformer embeddings
        nn.init.normal_(self.char_pos_embed.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor, token_diacs: torch.Tensor) -> torch.Tensor:
        # 1. Surface embedding lookup
        e_word = self.shared(token_ids)  # [B, L, D_MODEL]

        # 2. Position-aware diacritic embedding pooling
        if token_diacs.dim() == 2:
            token_diacs = token_diacs.unsqueeze(-1)

        # Truncate any slots beyond max characters in vocabulary (excess slots are purely padding)
        if token_diacs.size(-1) > self.max_chars:
            discarded = token_diacs[:, :, self.max_chars :]
            assert (discarded == C.PAD_ID).all(), (
                f"Truncation is discarding non-pad diacritic ids beyond "
                f"position {self.max_chars}. Found non-pad values in the "
                f"truncated region."
            )
            token_diacs = token_diacs[:, :, : self.max_chars]

        S = token_diacs.size(-1)
        diac_embeds = self.shared(token_diacs)  # [B, L, S, D_MODEL]

        pos_ids = torch.arange(S, device=token_diacs.device)
        pos_embeds = self.char_pos_embed(pos_ids).view(1, 1, S, -1).expand_as(diac_embeds)

        # Non-linear slot coupling: diacritic embedding + position embedding
        concat_per_slot = torch.cat([diac_embeds, pos_embeds], dim=-1)  # [B, L, S, 2*D_MODEL]
        combined = self.diac_pos_mlp(concat_per_slot)                   # [B, L, S, D_MODEL]

        # Mask padding slots so position embeddings do not leak in
        mask = (token_diacs != C.PAD_ID).unsqueeze(-1)
        combined = combined * mask

        # Sum over character positions within the token
        e_diacs = combined.sum(dim=2)  # [B, L, D_MODEL]

        # 3. Concat + Linear Projection Fusion
        return self.fusion(e_word, e_diacs)


class RelativePositionEmbedding(nn.Module):
    """Learnable relative position embeddings shared across layers."""

    def __init__(self, max_relative_positions: int, d_model: Optional[int] = None):
        super().__init__()
        self.max_relative_positions = max_relative_positions
        self.d_model = d_model or C.D_MODEL
        self.embedding = nn.Embedding(2 * max_relative_positions, self.d_model)

    def forward(self, length: int) -> torch.Tensor:
        device = self.embedding.weight.device
        positions = torch.arange(length, device=device)
        rel = positions.unsqueeze(0) - positions.unsqueeze(1)
        max_rel = self.max_relative_positions - 1
        rel = rel.clamp(-max_rel, max_rel) + max_rel
        return self.embedding(rel)
