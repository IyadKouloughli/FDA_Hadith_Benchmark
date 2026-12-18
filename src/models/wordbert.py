"""ArabicWordBERT model — Unified Tokenizer, dual-stream MLM.

Both surface (token_ids) and diacritic (token_diacs) streams are masked at
the same positions. The model predicts:
  - Surface head (MLMHead): original surface token ID at each masked position
  - Diacritic head (DiacHead): original diacritic ID at each masked position

Loss = mean(CrossEntropy_surface + CrossEntropy_diac) over masked positions.
This makes loss magnitude comparable to Base-MLM and ensures balanced gradients.
"""

import math
from typing import Dict, List, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from src.core import config as C
from src.models.embeddings import RelativePositionEmbedding, SharedEmbedding, WordBERTEmbedding
from src.models.heads import DiacHead, MLMHead
from src.models.layers import DebertaLayer


class ArabicWordBERT(nn.Module):
    """ArabicWordBERT encoder with shared embedding and disentangled relative attention."""

    def __init__(
        self,
        vocab_size: Optional[int] = None,
        d_model: Optional[int] = None,
        d_ff: Optional[int] = None,
        n_layers: Optional[int] = None,
        n_heads: Optional[int] = None,
        max_length: Optional[int] = None,
        dropout: Optional[float] = None,
        grad_ckpt: Optional[bool] = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size or C.VOCAB_SIZE
        self.d_model = d_model or C.D_MODEL
        self.d_ff = d_ff or C.D_FF
        self.n_layers = n_layers or C.N_LAYERS
        self.n_heads = n_heads or C.N_HEADS
        self.max_length = max_length or C.MAX_LENGTH
        self.dropout = dropout if dropout is not None else C.DROPOUT
        self.gradient_checkpointing = grad_ckpt if grad_ckpt is not None else C.GRAD_CKPT

        self.shared_embedding = SharedEmbedding(self.vocab_size, self.d_model)
        self.embedding = WordBERTEmbedding(self.shared_embedding, self.d_model, self.dropout)
        self.rel_pos_embed = RelativePositionEmbedding(self.max_length, self.d_model)
        self.layers = nn.ModuleList([
            DebertaLayer(self.rel_pos_embed, self.d_model, self.d_ff, self.n_heads, self.dropout)
            for _ in range(self.n_layers)
        ])
        self.final_norm = nn.LayerNorm(self.d_model, eps=1e-7)

    @staticmethod
    def _ckpt_layer(layer: nn.Module, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return layer(x, mask)

    def forward(
        self,
        token_ids: torch.Tensor,
        token_diacs: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.embedding(token_ids, token_diacs)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    self._ckpt_layer, layer, x, attention_mask, use_reentrant=False
                )
            else:
                x = layer(x, attention_mask)
        return self.final_norm(x)

    def freeze_layers(self, layer_indices: Union[List[int], range]) -> None:
        """Freeze specified transformer layer indices for curriculum training."""
        for idx in layer_indices:
            for param in self.layers[idx].parameters():
                param.requires_grad = False

    def unfreeze_layers(self, layer_indices: Union[List[int], range]) -> None:
        """Unfreeze specified transformer layer indices."""
        for idx in layer_indices:
            for param in self.layers[idx].parameters():
                param.requires_grad = True


class ArabicWordBERTForPretraining(nn.Module):
    """ArabicWordBERT encoder with surface MLM head + dynamic diacritic MLM head.

    Loss = mean(loss_surface_MLM, loss_diac_MLM).
    Both heads are trained jointly at the same masked positions.
    """

    def __init__(
        self,
        vocab_size: Optional[int] = None,
        diac_classes: Optional[int] = None,
        diac_id_min: Optional[int] = None,
        d_model: Optional[int] = None,
        d_ff: Optional[int] = None,
        n_layers: Optional[int] = None,
        n_heads: Optional[int] = None,
        max_length: Optional[int] = None,
        dropout: Optional[float] = None,
        label_smoothing: Optional[float] = None,
        grad_ckpt: Optional[bool] = None,
        max_diacs_per_token: Optional[int] = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size or C.VOCAB_SIZE
        self.diac_classes = diac_classes or C.DIAC_CLASSES
        self.diac_id_min = diac_id_min if diac_id_min is not None else C.DIAC_ID_MIN
        self.max_diacs_per_token = max_diacs_per_token or C.MAX_DIACS_PER_TOKEN
        self.d_model = d_model or C.D_MODEL
        self.label_smoothing = label_smoothing if label_smoothing is not None else C.LABEL_SMOOTHING

        self.encoder = ArabicWordBERT(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            d_ff=d_ff,
            n_layers=n_layers,
            n_heads=n_heads,
            max_length=max_length,
            dropout=dropout,
            grad_ckpt=grad_ckpt,
        )
        self.mlm_head = MLMHead(self.d_model, self.vocab_size)
        self.diac_head = DiacHead(
            self.d_model,
            self.diac_classes,
            max_diacs_per_token=self.max_diacs_per_token,
        )

        self.ce_loss = nn.CrossEntropyLoss(
            ignore_index=-1,
            label_smoothing=self.label_smoothing,
        )
        self.diac_ce_loss = nn.CrossEntropyLoss(
            ignore_index=-1,
            label_smoothing=self.label_smoothing,
        )

    def _loss_or_zero(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        ce: nn.CrossEntropyLoss,
    ) -> torch.Tensor:
        if not torch.any(labels != -1):
            return logits.sum() * 0.0
        return ce(logits, labels)

    def forward(
        self,
        token_ids: torch.Tensor,                        # [B, L]
        token_diacs: torch.Tensor,                      # [B, L, S]
        attention_mask: torch.Tensor,                   # [B, L]
        token_labels: Optional[torch.Tensor] = None,   # [B, L]
        diac_labels: Optional[torch.Tensor] = None,    # [B, L] (raw diacritic IDs)
    ) -> Dict[str, torch.Tensor]:
        hidden = self.encoder(token_ids, token_diacs, attention_mask)
        token_logits = self.mlm_head(hidden)    # [B, L, VOCAB_SIZE]
        diac_logits = self.diac_head(hidden)    # [B, L, DIAC_CLASSES]

        output: Dict[str, torch.Tensor] = {
            "token_logits": token_logits,
            "diac_logits": diac_logits,
        }

        if token_labels is not None:
            loss_surface = self._loss_or_zero(
                token_logits.reshape(-1, self.vocab_size),
                token_labels.reshape(-1),
                self.ce_loss,
            )
            output["loss_surface"] = loss_surface

        if diac_labels is not None:
            # diac_labels: [B, L, S] (multi-slot) or [B, L] (slot-0)
            if diac_labels.dim() == 2:
                target_logits = diac_logits[:, :, 0, :]  # [B, L, DIAC_CLASSES]
            else:
                target_logits = diac_logits  # [B, L, S, DIAC_CLASSES]

            shifted = torch.full_like(diac_labels, -1)
            valid_mask = (
                (diac_labels >= self.diac_id_min) &
                (diac_labels <= self.diac_id_min + self.diac_classes - 1)
            )
            shifted[valid_mask] = diac_labels[valid_mask] - self.diac_id_min
            loss_diac = self._loss_or_zero(
                target_logits.reshape(-1, self.diac_classes),
                shifted.reshape(-1),
                self.diac_ce_loss,
            )
            output["loss_diac"] = loss_diac

        # Joint total loss: if both heads have active targets, average them; otherwise use active head
        has_surface = "loss_surface" in output and token_labels is not None and torch.any(token_labels != -1)
        has_diac = "loss_diac" in output and diac_labels is not None and torch.any(diac_labels != -1)

        if has_surface and has_diac:
            output["loss_mlm"] = output["loss_surface"]
            output["loss_diac_mlm"] = output["loss_diac"]
            output["loss"] = (output["loss_surface"] + output["loss_diac"]) * 0.5
        elif has_surface:
            output["loss_mlm"] = output["loss_surface"]
            output["loss"] = output["loss_surface"]
        elif has_diac:
            output["loss_diac_mlm"] = output["loss_diac"]
            output["loss"] = output["loss_diac"]
        else:
            output["loss"] = (token_logits.sum() + diac_logits.sum()) * 0.0

        return output

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters()
        if trainable_only:
            return sum(p.numel() for p in params if p.requires_grad)
        return sum(p.numel() for p in params)
