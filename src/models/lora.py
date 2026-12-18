"""Low-rank adapters for FDA-MLM Linear modules."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Linear):
    def __init__(
        self,
        base: nn.Linear,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.05,
    ) -> None:
        super().__init__(
            base.in_features,
            base.out_features,
            bias=base.bias is not None,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        self.weight.data.copy_(base.weight.data)
        if base.bias is not None:
            self.bias.data.copy_(base.bias.data)

        if r < 1:
            raise ValueError("LoRA rank must be positive")
        self.r = r
        self.scaling = alpha / r
        self.lora_dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(
            torch.zeros(r, base.in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, r, device=base.weight.device, dtype=base.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        result = F.linear(input, self.weight, self.bias)
        lora = F.linear(
            F.linear(self.lora_dropout(input), self.lora_A),
            self.lora_B,
        )
        return result + lora * self.scaling


def apply_lora(
    module: nn.Module,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_suffixes: Iterable[str] = (
        "attn.q_proj",
        "attn.k_proj",
        "attn.v_proj",
        "attn.o_proj",
        "attn.pos_key_proj",
        "attn.pos_query_proj",
        "ff1",
        "ff2",
    ),
) -> int:
    suffixes = tuple(target_suffixes)
    replaced = 0

    def visit(parent: nn.Module, prefix: str = "") -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and any(
                full_name == suffix or full_name.endswith(suffix)
                for suffix in suffixes
            ):
                setattr(parent, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1
            else:
                visit(child, full_name)

    visit(module)
    return replaced


def mark_base_frozen(model: nn.Module) -> None:
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.endswith("lora_A") or name.endswith("lora_B"))


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

