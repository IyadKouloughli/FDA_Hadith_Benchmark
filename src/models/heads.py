"""Output heads for ArabicWordBERT FDA-MLM.

- MLMHead: Predicts masked surface subword IDs [B, L, VOCAB_SIZE].
- MultiDiacHead / DiacHead: Predicts all diacritic classes across all slots [B, L, S, DIAC_CLASSES].
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core import config as C


class MLMHead(nn.Module):
    """Predict masked surface subword tokens."""

    def __init__(self, d_model: Optional[int] = None, vocab_size: Optional[int] = None):
        super().__init__()
        self.d_model = d_model or C.D_MODEL
        self.vocab_size = vocab_size or C.VOCAB_SIZE

        self.dense = nn.Linear(self.d_model, self.d_model)
        self.act = nn.GELU()
        self.layer_norm = nn.LayerNorm(self.d_model, eps=1e-7)
        self.decoder = nn.Linear(self.d_model, self.vocab_size)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: [B, L, D_MODEL] -> [B, L, VOCAB_SIZE]
        x = self.act(self.dense(hidden))
        x = self.layer_norm(x)
        return self.decoder(x)


class MultiDiacHead(nn.Module):
    """Predict canonical diacritic classes for ALL character slots of a token.

    Outputs logits over all diacritic classes for each slot:
      hidden: [B, L, D_MODEL] -> [B, L, MAX_DIACS_PER_TOKEN, DIAC_CLASSES]

    Uses a learned slot position embedding to give each character slot in the token
    (slot 0, slot 1, ..., slot S-1) position-aware inductive bias before decoding.
    """

    def __init__(
        self,
        d_model: Optional[int] = None,
        diac_classes: Optional[int] = None,
        max_diacs_per_token: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model or C.D_MODEL
        self.diac_classes = diac_classes or C.DIAC_CLASSES
        self.max_diacs_per_token = max_diacs_per_token or C.MAX_DIACS_PER_TOKEN

        # Learnable slot embedding for within-token character slots
        self.slot_embed = nn.Embedding(self.max_diacs_per_token, self.d_model)
        self.dense = nn.Linear(self.d_model, self.d_model)
        self.act = nn.GELU()
        self.layer_norm = nn.LayerNorm(self.d_model, eps=1e-7)
        self.decoder = nn.Linear(self.d_model, self.diac_classes)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: [B, L, D_MODEL]
        B, L, D = hidden.shape
        S = self.max_diacs_per_token

        # 1. Project token hidden states: [B, L, D] -> [B, L, D] (16x fewer matrix FLOPs)
        h_proj = F.linear(hidden, self.dense.weight)

        # 2. Project slot embeddings with bias: [S, D] (only S=16 vectors)
        slots = torch.arange(S, device=hidden.device)
        slot_emb = self.slot_embed(slots)
        slot_proj = self.dense(slot_emb).view(1, 1, S, D)

        # 3. Add projected representations (mathematically identical to self.dense(h_slot))
        x = self.act(h_proj.unsqueeze(2) + slot_proj)
        x = self.layer_norm(x)
        logits = self.decoder(x)  # [B, L, S, DIAC_CLASSES]
        return logits


# Alias DiacHead to MultiDiacHead for seamless compatibility
DiacHead = MultiDiacHead
