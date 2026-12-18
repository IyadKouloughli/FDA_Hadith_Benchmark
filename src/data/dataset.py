"""ArabicWordBERT dataset, collator, and masking utilities — dynamic dual-stream MLM with Multi-Diacritic Heads.

Both the surface-stream (token_ids) and the diacritic-stream (token_diacs)
are masked at the same selected positions.
Multi-Diacritic Heads predict the canonical diacritic classes for ALL character
slots in the token (up to MAX_DIACS_PER_TOKEN).
"""

import array
import json
import math
import os
import random
import struct
from typing import Any, Callable, Dict, List, Optional

import torch
from torch.utils.data import Dataset

from src.core import config as C


def get_special_ids() -> set:
    return {C.PAD_ID, C.CLS_ID, C.SEP_ID, C.SPACE_ID}


def get_curriculum_stage(step: int, total_steps: int) -> str:
    """Deterministic curriculum stage used for logging, checkpoints, and transitions."""
    if hasattr(C, "PHASE1_STEP_END") and total_steps >= 21000:
        if step < C.PHASE1_STEP_END:
            return "phase1"
        if step < C.BLEND_1_2_STEP_END:
            return "blend_1_2"
        if step < C.PHASE2_STEP_END:
            return "phase2"
        if step < C.BLEND_2_3_STEP_END:
            return "blend_2_3"
        return "phase3"

    frac = step / max(1, total_steps)
    if frac < C.PHASE1_END:
        return "phase1"
    if frac < C.BLEND_1_2_END:
        return "blend_1_2"
    if frac < C.PHASE2_END:
        return "phase2"
    if frac < C.BLEND_2_3_END:
        return "blend_2_3"
    return "phase3"


def get_phase(
    step: int,
    total_steps: int,
    rng: Optional[random.Random] = None,
) -> str:
    """Return the actual masking phase for this batch."""
    rng = rng or random
    stage = get_curriculum_stage(step, total_steps)
    if stage == "phase1":
        return "phase1"
    if stage == "blend_1_2":
        return "phase1" if rng.random() < 0.50 else "phase2"
    if stage == "phase2":
        return "phase2"
    if stage == "blend_2_3":
        if hasattr(C, "PHASE1_STEP_END") and total_steps >= 21000:
            span = C.BLEND_2_3_STEP_END - C.PHASE2_STEP_END
            frac = (step - C.PHASE2_STEP_END) / max(1, span)
        else:
            span = C.BLEND_2_3_END - C.PHASE2_END
            frac = ((step / max(1, total_steps)) - C.PHASE2_END) / max(1e-6, span)
        return "phase3" if rng.random() < frac else "phase2"
    return "phase3"


def get_word_groups(
    token_ids: List[int],
    word_ids: Optional[List[int]] = None,
) -> List[List[int]]:
    """Return token-position groups belonging to original words."""
    specials = get_special_ids()
    if word_ids is not None:
        groups_by_word: Dict[int, List[int]] = {}
        order: List[int] = []
        for i, wid in enumerate(word_ids):
            if wid is None or wid < 0 or token_ids[i] in specials:
                continue
            if wid not in groups_by_word:
                groups_by_word[wid] = []
                order.append(wid)
            groups_by_word[wid].append(i)
        return [groups_by_word[wid] for wid in order]

    groups: List[List[int]] = []
    current: List[int] = []
    for i, tid in enumerate(token_ids):
        if tid in specials:
            if current:
                groups.append(current)
                current = []
        else:
            current.append(i)
    if current:
        groups.append(current)
    return groups


def _ceil_count(total: int, rate: float) -> int:
    if total <= 0 or rate <= 0:
        return 0
    return max(1, math.ceil(total * rate))


def _apply_8010_surface(token_id: int, rng: random.Random) -> int:
    r = rng.random()
    if r < C.MASK_PROB:
        return C.MASK_SURFACE_ID
    if r < C.MASK_PROB + C.KEEP_PROB:
        return token_id
    rand_min = max(C.SURFACE_RAND_MIN, C.DIAC_ID_MAX + 1)
    if rand_min < C.VOCAB_SIZE:
        return rng.randint(rand_min, C.VOCAB_SIZE - 1)
    return token_id


def _apply_8010_diac(diac_ids: List[int], rng: random.Random) -> List[int]:
    """80/10/10 replacement for the diacritic slot list at one token position."""
    r = rng.random()
    if r < C.MASK_PROB:
        return [C.MASK_DIAC_ID] * len(diac_ids)
    if r < C.MASK_PROB + C.KEEP_PROB:
        return diac_ids
    return [rng.randint(C.DIAC_ID_MIN, C.DIAC_ID_MAX) for _ in diac_ids]


def _mask_phase1(
    tids: List[int],
    tlabs: List[int],
    tdiacs: List[List[int]],
    dlabs: List[List[int]],
    rng: random.Random,
) -> None:
    specials = get_special_ids()
    valid = [i for i, tid in enumerate(tids) if tid not in specials]
    rng.shuffle(valid)

    n_mlm = min(_ceil_count(len(valid), C.P1_MLM_RATE), len(valid))
    pool_mlm = valid[:n_mlm]

    for i in pool_mlm:
        tlabs[i] = tids[i]
        dlabs[i] = list(tdiacs[i])  # Preserve all diacritic slots of the token
        tids[i] = _apply_8010_surface(tids[i], rng)
        tdiacs[i] = _apply_8010_diac(tdiacs[i], rng)


def _mask_phase2(
    tids: List[int],
    tlabs: List[int],
    tdiacs: List[List[int]],
    dlabs: List[List[int]],
    word_ids: Optional[List[int]],
    rng: random.Random,
) -> None:
    groups = get_word_groups(tids, word_ids)
    rng.shuffle(groups)

    n_wwm = min(_ceil_count(len(groups), C.P2_WWM_RATE), len(groups))
    pool_wwm = groups[:n_wwm]

    for group in pool_wwm:
        for i in group:
            tlabs[i] = tids[i]
            dlabs[i] = list(tdiacs[i])  # Preserve all diacritic slots of the token
            tids[i] = _apply_8010_surface(tids[i], rng)
            tdiacs[i] = _apply_8010_diac(tdiacs[i], rng)


def _mask_phase3(
    tids: List[int],
    tlabs: List[int],
    tdiacs: List[List[int]],
    dlabs: List[List[int]],
) -> None:
    """Phase 3 (Full-Sequence Diacritization):
    - Surface tokens are 100% UNMASKED (natural sentence given as input).
    - Surface labels remain -1 (no surface MLM loss).
    - Diacritic inputs are set to NONE_DIAC_ID (100% unvocalized input).
    - Diacritic labels receive 100% gold targets for all valid character slots.
    """
    specials = get_special_ids()
    none_id = getattr(C, "NONE_DIAC_ID", 7)
    for i in range(len(tids)):
        if tids[i] not in specials and len(tdiacs[i]) > 0:
            dlabs[i] = list(tdiacs[i])  # Gold diacritics as targets
            tdiacs[i] = [none_id] * len(tdiacs[i])  # Raw unvocalized input


def _ensure_slot_count(diac_list: List[int], where: str) -> None:
    if len(diac_list) > C.MAX_DIACS_PER_TOKEN:
        raise ValueError(
            f"{where} has {len(diac_list)} diacritics, exceeding "
            f"C.MAX_DIACS_PER_TOKEN={C.MAX_DIACS_PER_TOKEN}."
        )


def apply_masking(
    batch: Dict[str, Any],
    phase: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Apply dual-stream MLM masking across all character slots."""
    if phase not in {"phase1", "phase2", "phase3"}:
        raise ValueError(f"phase must be 'phase1', 'phase2', or 'phase3', got {phase!r}")

    B, L = batch["token_ids"].shape
    S = C.MAX_DIACS_PER_TOKEN

    token_ids = batch["token_ids"].clone()
    token_diacs = batch["token_diacs"].clone()
    diac_lens = batch["diac_lengths"].clone()
    word_ids_tensor = batch.get("word_ids")

    token_labels = torch.full((B, L), -1, dtype=torch.long)
    diac_labels = torch.full((B, L, S), -1, dtype=torch.long)

    rng = random.Random(seed)

    for b in range(B):
        tids = token_ids[b].tolist()
        word_ids = word_ids_tensor[b].tolist() if word_ids_tensor is not None else None

        tdiacs: List[List[int]] = []
        for pos in range(L):
            nd = int(diac_lens[b, pos].item())
            slot_ids = token_diacs[b, pos, :nd].tolist()
            tdiacs.append(slot_ids)

        tlabs = [-1] * L
        dlabs: List[List[int]] = [[] for _ in range(L)]

        if phase == "phase1":
            _mask_phase1(tids, tlabs, tdiacs, dlabs, rng)
        elif phase == "phase2":
            _mask_phase2(tids, tlabs, tdiacs, dlabs, word_ids, rng)
        else:
            _mask_phase3(tids, tlabs, tdiacs, dlabs)

        token_ids[b] = torch.tensor(tids, dtype=torch.long)
        token_labels[b] = torch.tensor(tlabs, dtype=torch.long)

        # Populate multi-slot diac labels
        for pos in range(L):
            if len(dlabs[pos]) > 0:
                for s_idx, d_val in enumerate(dlabs[pos][:S]):
                    diac_labels[b, pos, s_idx] = d_val

        for pos, slot_list in enumerate(tdiacs):
            nd = len(slot_list)
            token_diacs[b, pos, :] = C.PAD_ID
            if nd > 0:
                token_diacs[b, pos, :nd] = torch.tensor(slot_list, dtype=torch.long)
            diac_lens[b, pos] = nd

    out = {
        "token_ids": token_ids,
        "token_diacs": token_diacs,
        "attention_mask": batch["attention_mask"],
        "diac_lengths": diac_lens,
        "token_labels": token_labels,
        "diac_labels": diac_labels,
    }
    if word_ids_tensor is not None:
        out["word_ids"] = word_ids_tensor
    return out


class ArabicWordDataset(Dataset):
    """Memory-efficient dataset for ArabicWordBERT.
    Uses fast byte-offset indexing so memory usage is only ~12 MB instead of 16 GB
    for 1.64 million samples. Supports max_samples for fast dry runs and smoke tests.
    """

    def __init__(self, jsonl_path: str, max_samples: Optional[int] = None):
        if not os.path.isfile(jsonl_path):
            raise FileNotFoundError(f"Encoded JSONL not found: {jsonl_path}")

        self.jsonl_path = jsonl_path
        self.max_samples = max_samples
        self.file = None  # Lazily opened per worker process

        # If max_samples is small (e.g. <= 10,000 like in dry_run or validation),
        # load lines directly into memory for maximum speed!
        if max_samples is not None and max_samples <= 10000:
            self.in_memory = True
            self.samples: List[Dict[str, Any]] = []
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    self._clean_record(obj)
                    self.samples.append(obj)
                    if len(self.samples) >= max_samples:
                        break
            self.length = len(self.samples)
        else:
            # For large datasets (e.g. full 1.64M train set), use byte offset indexing!
            self.in_memory = False
            self.offsets = array.array("Q")

            # Check for cached binary index
            idx_path = jsonl_path + ".idx"
            src_mtime = os.path.getmtime(jsonl_path)
            src_size = os.path.getsize(jsonl_path)

            valid_cache = False
            if os.path.isfile(idx_path):
                try:
                    with open(idx_path, "rb") as f_idx:
                        header = f_idx.read(16)
                        if len(header) == 16:
                            cached_mtime, cached_size = struct.unpack("dd", header)
                            if abs(cached_mtime - src_mtime) < 1.0 and int(cached_size) == src_size:
                                self.offsets.fromfile(f_idx, (src_size // 100))
                                valid_cache = True
                except Exception:
                    valid_cache = False

            if not valid_cache:
                self.offsets = array.array("Q")
                with open(jsonl_path, "rb") as f:
                    pos = 0
                    for line in f:
                        if line.strip():
                            self.offsets.append(pos)
                            if max_samples is not None and len(self.offsets) >= max_samples:
                                break
                        pos += len(line)

                # Cache index to disk if full dataset
                if max_samples is None:
                    try:
                        with open(idx_path, "wb") as f_idx:
                            f_idx.write(struct.pack("dd", src_mtime, float(src_size)))
                            self.offsets.tofile(f_idx)
                    except Exception:
                        pass

            self.length = len(self.offsets)

    def _clean_record(self, obj: Dict[str, Any]) -> None:
        token_ids = obj["token_ids"]
        token_diacs = obj["token_diacs"]
        word_ids = obj.get("word_ids")

        if len(token_ids) > C.MAX_LENGTH:
            token_ids = token_ids[: C.MAX_LENGTH]
            token_diacs = token_diacs[: C.MAX_LENGTH]
            token_ids[-1] = C.SEP_ID
            token_diacs[-1] = [C.SEP_ID]
            obj["token_ids"] = token_ids
            obj["token_diacs"] = token_diacs
            if word_ids is not None:
                word_ids = word_ids[: C.MAX_LENGTH]
                word_ids[-1] = -1
                obj["word_ids"] = word_ids

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.in_memory:
            sample = self.samples[idx]
        else:
            if self.file is None:
                self.file = open(self.jsonl_path, "r", encoding="utf-8")
            self.file.seek(self.offsets[idx])
            line = self.file.readline()
            sample = json.loads(line)
            self._clean_record(sample)

        out = {
            "token_ids": torch.tensor(sample["token_ids"], dtype=torch.long),
            "token_diacs": sample["token_diacs"],
        }
        if "word_ids" in sample:
            out["word_ids"] = sample["word_ids"]
        return out


class ArabicCollator:
    """Pad samples to batch and apply dual-stream MLM multi-slot masking."""

    def __init__(self, phase_fn: Optional[Callable[[int], str]] = None, is_val: bool = False):
        self.phase_fn = phase_fn
        self.is_val = is_val
        self._step = 0

    def set_step(self, step: int) -> None:
        self._step = step

    def __call__(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(s["token_ids"].size(0) for s in samples)
        B = len(samples)
        S = C.MAX_DIACS_PER_TOKEN
        has_word_ids = any("word_ids" in s for s in samples)

        token_ids_tensor = torch.full((B, max_len), C.PAD_ID, dtype=torch.long)
        token_diacs_tensor = torch.full((B, max_len, S), C.PAD_ID, dtype=torch.long)
        token_labels_tensor = torch.full((B, max_len), -1, dtype=torch.long)
        diac_labels_tensor = torch.full((B, max_len, S), -1, dtype=torch.long)
        attention_mask_tensor = torch.zeros((B, max_len), dtype=torch.bool)
        diac_lens_tensor = torch.ones((B, max_len), dtype=torch.long)
        word_ids_tensor = torch.full((B, max_len), -1, dtype=torch.long) if has_word_ids else None

        phase = self.phase_fn(self._step) if self.phase_fn is not None else None
        seed = 42 + self._step
        rng = random.Random(seed) if phase is not None else None

        for b, s in enumerate(samples):
            L = s["token_ids"].size(0)
            tids = s["token_ids"].tolist()
            word_ids = s.get("word_ids")
            tdiacs = [list(slots) for slots in s["token_diacs"]]

            tlabs = [-1] * L
            dlabs: List[List[int]] = [[] for _ in range(L)]

            if phase == "phase1":
                _mask_phase1(tids, tlabs, tdiacs, dlabs, rng)
            elif phase == "phase2":
                _mask_phase2(tids, tlabs, tdiacs, dlabs, word_ids, rng)
            elif phase == "phase3":
                _mask_phase3(tids, tlabs, tdiacs, dlabs)

            token_ids_tensor[b, :L] = torch.tensor(tids, dtype=torch.long)
            token_labels_tensor[b, :L] = torch.tensor(tlabs, dtype=torch.long)
            attention_mask_tensor[b, :L] = True

            if has_word_ids and word_ids is not None:
                word_ids_tensor[b, :len(word_ids)] = torch.tensor(word_ids, dtype=torch.long)

            for pos in range(L):
                slots = tdiacs[pos]
                nd = len(slots)
                diac_lens_tensor[b, pos] = nd
                if nd > 0:
                    token_diacs_tensor[b, pos, :min(nd, S)] = torch.tensor(slots[:S], dtype=torch.long)

                if dlabs[pos]:
                    target_d = dlabs[pos][:S]
                    diac_labels_tensor[b, pos, :len(target_d)] = torch.tensor(target_d, dtype=torch.long)

        out = {
            "token_ids": token_ids_tensor,
            "token_diacs": token_diacs_tensor,
            "attention_mask": attention_mask_tensor,
            "diac_lengths": diac_lens_tensor,
            "token_labels": token_labels_tensor,
            "diac_labels": diac_labels_tensor,
        }
        if has_word_ids:
            out["word_ids"] = word_ids_tensor
        return out


def compute_accuracy_metrics(
    token_logits: torch.Tensor,  # [B, L, VOCAB_SIZE]
    diac_logits: torch.Tensor,   # [B, L, S, DIAC_CLASSES] or [B, L, DIAC_CLASSES]
    token_labels: torch.Tensor,  # [B, L]
    diac_labels: torch.Tensor,   # [B, L, S] or [B, L] raw IDs
) -> Dict[str, float]:
    """Compute cluster, surface, and multi-slot diacritic accuracies."""
    mask = (token_labels != -1)
    has_surface = (mask.sum().item() > 0)

    # Handle multi-slot vs single-slot diacritic shapes
    if diac_logits.dim() == 4 and diac_labels.dim() == 3:
        diac_preds = diac_logits.argmax(dim=-1)  # [B, L, S] in [0, DIAC_CLASSES)

        shifted_diac_labels = torch.full_like(diac_labels, -1)
        valid_diac = (diac_labels >= C.DIAC_ID_MIN) & (diac_labels <= C.DIAC_ID_MAX)
        shifted_diac_labels[valid_diac] = diac_labels[valid_diac] - C.DIAC_ID_MIN

        # Slot-level correct
        slot_correct = (diac_preds == shifted_diac_labels) & valid_diac
        num_valid_slots = valid_diac.sum().item()
        diac_slot_acc = slot_correct.sum().item() / max(1, num_valid_slots)

        # Token-level: all active slots of the token must be correct
        valid_per_token = valid_diac.sum(dim=-1)  # [B, L]
        correct_per_token = slot_correct.sum(dim=-1)  # [B, L]
        token_diac_ok = (correct_per_token == valid_per_token) & (valid_per_token > 0)
    else:
        # Fallback for 2D single-slot
        if diac_logits.dim() == 4:
            diac_preds = diac_logits[:, :, 0, :].argmax(dim=-1)
        else:
            diac_preds = diac_logits.argmax(dim=-1)

        target_labels = diac_labels[:, :, 0] if diac_labels.dim() == 3 else diac_labels
        shifted_diac_labels = torch.full_like(target_labels, -1)
        valid_diac = (target_labels >= C.DIAC_ID_MIN) & (target_labels <= C.DIAC_ID_MAX)
        shifted_diac_labels[valid_diac] = target_labels[valid_diac] - C.DIAC_ID_MIN

        slot_correct = (diac_preds == shifted_diac_labels) & valid_diac
        diac_slot_acc = slot_correct.sum().item() / max(1, valid_diac.sum().item())
        token_diac_ok = slot_correct

    if not has_surface:
        # Phase 3: Pure sequence diacritization evaluation
        num_valid_tokens = (valid_diac.sum(dim=-1) > 0).sum().item() if diac_labels.dim() == 3 else valid_diac.sum().item()
        token_diac_acc = token_diac_ok.sum().item() / max(1, num_valid_tokens)
        return {
            "full_cluster": token_diac_acc,
            "letter_only": 1.0,
            "diacritic_only": token_diac_acc,
            "diac_slot_accuracy": diac_slot_acc,
        }

    token_preds = token_logits.argmax(dim=-1)   # [B, L]
    letter_correct = (token_preds == token_labels) & mask
    diac_correct = token_diac_ok & mask
    both_correct = letter_correct & diac_correct
    n_masked = mask.sum().item()

    return {
        "full_cluster": both_correct.sum().item() / n_masked,
        "letter_only": letter_correct.sum().item() / n_masked,
        "diacritic_only": diac_correct.sum().item() / n_masked,
        "diac_slot_accuracy": diac_slot_acc,
    }

    both_correct = letter_correct & diac_correct
    n_masked = mask.sum().item()

    return {
        "full_cluster": both_correct.sum().item() / n_masked,
        "letter_only": letter_correct.sum().item() / n_masked,
        "diacritic_only": diac_correct.sum().item() / n_masked,
        "diac_slot_accuracy": diac_slot_acc,
    }
