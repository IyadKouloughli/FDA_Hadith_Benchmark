"""ArabicWordBERT Pretraining Pipeline — Dynamic Unified Tokenizer, Dual-Stream MLM.

Both surface (token_ids) and diacritic (token_diacs) streams are masked at
the same positions. The model predicts:
  - Surface head: original token ID
  - Diacritic head: original canonical diacritic ID

Loss = mean(loss_surface + loss_diac).
Curriculum: Phase 1 (token masking) -> Blend -> Phase 2 (whole-word masking).
"""

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime
from typing import Dict, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

try:
    from torch.amp import GradScaler, autocast
except ImportError:
    from torch.cuda.amp import GradScaler, autocast

from src.core import config as C
from src.data.dataset import (
    ArabicCollator,
    ArabicWordDataset,
    compute_accuracy_metrics,
    get_curriculum_stage,
    get_phase,
)
from src.models.wordbert import ArabicWordBERTForPretraining


def _make_scaler(enabled: bool) -> GradScaler:
    try:
        return GradScaler("cuda", enabled=enabled)
    except TypeError:
        return GradScaler(enabled=enabled)


def _autocast(enabled: bool):
    if not enabled:
        from contextlib import nullcontext
        return nullcontext()
    try:
        return autocast("cuda")
    except TypeError:
        return autocast()


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
):
    """Cosine decay scheduler with linear warmup."""

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / max(1, num_warmup_steps)
        progress = float(current_step - num_warmup_steps) / max(
            1, num_training_steps - num_warmup_steps
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    model: ArabicWordBERTForPretraining,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    step: int,
    best_val_loss: float,
    current_stage: str,
    path: str,
    elapsed_seconds: float = 0.0,
) -> None:
    """Save checkpoint reliably with local NVMe shadow copy and FUSE write flush."""
    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "current_stage": current_stage,
        "vocab_size": C.VOCAB_SIZE,
        "diac_classes": C.DIAC_CLASSES,
        "diac_id_min": C.DIAC_ID_MIN,
        "elapsed_seconds": elapsed_seconds,
    }

    # 1. Save to local fast NVMe shadow copy first (instant, never fails with FUSE network errors)
    local_shadow_dir = tempfile.gettempdir()
    local_shadow_path = os.path.join(
        local_shadow_dir, "arabicwordbert_" + os.path.basename(path)
    )
    local_saved = False
    try:
        torch.save(payload, local_shadow_path)
        local_saved = True
    except Exception as e:
        print(f"[!] Warning: Could not write local shadow checkpoint: {e}", flush=True)

    # 2. Ensure target directory exists and save/copy to target path (e.g. Google Drive)
    dir_part = os.path.dirname(path)
    if dir_part:
        os.makedirs(dir_part, exist_ok=True)

    target_saved = False
    if local_saved and os.path.isfile(local_shadow_path):
        try:
            # shutil.copyfile directly overwrites target without atomic rename (avoids Google Drive FUSE bug)
            shutil.copyfile(local_shadow_path, path)
            target_saved = True
        except Exception as e:
            try:
                torch.save(payload, path)
                target_saved = True
            except Exception as exc2:
                print(f"[ERROR] Could not save checkpoint to target path '{path}': {exc2}", flush=True)
                print(f"[INFO] However, local shadow copy is preserved at: {local_shadow_path}", flush=True)
    else:
        try:
            torch.save(payload, path)
            target_saved = True
        except Exception as e:
            print(f"[ERROR] Could not save checkpoint to '{path}': {e}", flush=True)

    # 3. Force FUSE writeback buffer to flush to persistent Google Drive storage
    if hasattr(os, "sync"):
        try:
            os.sync()
        except Exception:
            pass

    # 4. Explicit stdout verification confirmation
    if target_saved and os.path.isfile(path):
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"[*] Checkpoint saved: {path} ({size_mb:.1f} MB, step {step})", flush=True)
    elif local_saved and os.path.isfile(local_shadow_path):
        size_mb = os.path.getsize(local_shadow_path) / (1024 * 1024)
        print(f"[*] Checkpoint saved locally only: {local_shadow_path} ({size_mb:.1f} MB, step {step})", flush=True)


def load_checkpoint(
    model: ArabicWordBERTForPretraining,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    path: str,
) -> Tuple[int, float, str, float]:
    """Load checkpoint with automatic fallbacks:
    1. Primary path (e.g. latest_checkpoint.pt)
    2. Local shadow copy (/tmp/arabicwordbert_latest_checkpoint.pt)
    3. Best model fallback (best_model.pt in same directory)
    4. Local shadow copy of best model (/tmp/arabicwordbert_best_model.pt)
    """
    tmp_path = os.path.join(
        tempfile.gettempdir(),
        "arabicwordbert_" + os.path.basename(path),
    )
    ckpt_dir = os.path.dirname(path)
    best_path = os.path.join(ckpt_dir, "best_model.pt") if ckpt_dir else "best_model.pt"
    tmp_best_path = os.path.join(tempfile.gettempdir(), "arabicwordbert_best_model.pt")

    load_path = None
    if os.path.isfile(path) and os.path.getsize(path) > 1024:
        load_path = path
    elif os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 1024:
        print(f"[*] Target checkpoint '{path}' not found; loading from shadow copy: {tmp_path}", flush=True)
        load_path = tmp_path
    elif os.path.isfile(best_path) and os.path.getsize(best_path) > 1024:
        print(f"[*] Target checkpoint '{path}' not found; falling back to best model: {best_path}", flush=True)
        load_path = best_path
    elif os.path.isfile(tmp_best_path) and os.path.getsize(tmp_best_path) > 1024:
        print(f"[*] Loading from local shadow copy of best model: {tmp_best_path}", flush=True)
        load_path = tmp_best_path

    if load_path is None:
        print(f"[!] No valid checkpoint found for '{path}'. Starting fresh from step 0.", flush=True)
        return 0, float("inf"), get_curriculum_stage(0, C.TOTAL_STEPS), 0.0

    print(f"[*] Loading checkpoint from: {load_path} ({os.path.getsize(load_path) / (1024*1024):.1f} MB)...", flush=True)
    ckpt = torch.load(load_path, map_location="cpu")
    try:
        model.load_state_dict(ckpt["model"])
        if optimizer is not None and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and "scaler" in ckpt and hasattr(scaler, "load_state_dict"):
            scaler.load_state_dict(ckpt["scaler"])
    except RuntimeError as exc:
        print(f"[!] Checkpoint at {load_path} is incompatible: {exc}. Starting fresh.")
        return 0, float("inf"), get_curriculum_stage(0, C.TOTAL_STEPS), 0.0

    step = int(ckpt.get("step", 0))
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    current_stage = ckpt.get("current_stage", get_curriculum_stage(step, C.TOTAL_STEPS))
    elapsed_seconds = float(ckpt.get("elapsed_seconds", 0.0))
    print(
        f"[*] Resumed from step {step} (source: {load_path}, "
        f"best val loss: {best_val_loss:.4f}, stage: {current_stage}, "
        f"elapsed: {int(elapsed_seconds // 3600)}h {int((elapsed_seconds % 3600) // 60)}m)",
        flush=True,
    )
    return step, best_val_loss, current_stage, elapsed_seconds


def _make_optimizer(
    model: ArabicWordBERTForPretraining,
    lr: Optional[float] = None,
) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in ("bias", "layer_norm", "LayerNorm")):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": C.WEIGHT_DECAY},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=(lr if lr is not None else C.LR),
    )


def _move_batch(batch: dict, device: torch.device) -> dict:
    return {
        "token_ids": batch["token_ids"].to(device),
        "token_diacs": batch["token_diacs"].to(device),
        "attention_mask": batch["attention_mask"].to(device),
        "token_labels": batch["token_labels"].to(device),
        "diac_labels": batch["diac_labels"].to(device),
    }


def _infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def _set_global_seeds(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)


def evaluate(
    model: ArabicWordBERTForPretraining,
    val_loader: DataLoader,
    device: torch.device,
    val_collator: ArabicCollator,
    eval_steps: Optional[int] = None,
    current_step: int = 0,
) -> Dict[str, float]:
    """Run validation evaluation computing loss and accuracies."""
    model.eval()
    total_loss = 0.0
    total_loss_surface = 0.0
    total_loss_diac = 0.0
    acc_sums = {"full_cluster": 0.0, "letter_only": 0.0, "diacritic_only": 0.0}
    num_batches = 0

    val_collator.set_step(current_step)
    with torch.no_grad():
        for b_idx, raw_batch in enumerate(val_loader):
            if eval_steps and b_idx >= eval_steps:
                break
            masked_batch = val_collator(raw_batch)
            batch = _move_batch(masked_batch, device)

            with _autocast(C.FP16):
                outputs = model(
                    token_ids=batch["token_ids"],
                    token_diacs=batch["token_diacs"],
                    attention_mask=batch["attention_mask"],
                    token_labels=batch["token_labels"],
                    diac_labels=batch["diac_labels"],
                )

            loss = outputs["loss"].item()
            total_loss += loss
            total_loss_surface += outputs.get("loss_surface", outputs["loss"]).item()
            total_loss_diac += outputs.get("loss_diac", outputs["loss"]).item()

            metrics = compute_accuracy_metrics(
                token_logits=outputs["token_logits"],
                diac_logits=outputs["diac_logits"],
                token_labels=batch["token_labels"],
                diac_labels=batch["diac_labels"],
            )
            for k in acc_sums:
                acc_sums[k] += metrics[k]
            num_batches += 1
            del outputs, masked_batch, batch

    model.train()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if num_batches == 0:
        return {"val_loss": 0.0, "val_loss_surface": 0.0, "val_loss_diac": 0.0}

    val_loss = total_loss / num_batches
    val_loss_surface = total_loss_surface / num_batches
    val_loss_diac = total_loss_diac / num_batches

    return {
        "val_loss": val_loss,
        "val_loss_surface": val_loss_surface,
        "val_loss_diac": val_loss_diac,
        "val_ppl_surface": math.exp(min(20.0, val_loss_surface)),
        "val_ppl_diac": math.exp(min(20.0, val_loss_diac)),
        "val_acc_full": acc_sums["full_cluster"] / num_batches,
        "val_acc_letter": acc_sums["letter_only"] / num_batches,
        "val_acc_diac": acc_sums["diacritic_only"] / num_batches,
    }


class TrainingLogger:
    """Robust multi-sink training logger designed for Google Colab FUSE and local training.
    
    Features:
      1. Primary JSONL log in checkpoint_dir/train_log.jsonl
      2. Human-readable CSV log in checkpoint_dir/train_log.csv (real-time train/val loss monitoring)
      3. NVMe shadow copies in local OS temp directory to survive Colab FUSE disconnects
      4. Explicit fsync on every log write ensuring remote storage persistence
      5. Live JSON status snapshot in checkpoint_dir/training_summary.json
    """

    def __init__(self, checkpoint_dir: str):
        self.ckpt_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        self.jsonl_path = os.path.join(checkpoint_dir, "train_log.jsonl")
        self.csv_path = os.path.join(checkpoint_dir, "train_log.csv")
        self.summary_path = os.path.join(checkpoint_dir, "training_summary.json")

        shadow_dir = tempfile.gettempdir()
        self.shadow_jsonl_path = os.path.join(shadow_dir, "arabicwordbert_train_log.jsonl")
        self.shadow_csv_path = os.path.join(shadow_dir, "arabicwordbert_train_log.csv")

        self.fh_jsonl = open(self.jsonl_path, "a", encoding="utf-8")
        try:
            self.fh_shadow_jsonl = open(self.shadow_jsonl_path, "a", encoding="utf-8")
        except Exception:
            self.fh_shadow_jsonl = None

        csv_exists = os.path.exists(self.csv_path) and os.path.getsize(self.csv_path) > 0
        self.fh_csv = open(self.csv_path, "a", encoding="utf-8", newline="")
        try:
            self.fh_shadow_csv = open(self.shadow_csv_path, "a", encoding="utf-8", newline="")
        except Exception:
            self.fh_shadow_csv = None

        self.csv_fields = [
            "step",
            "timestamp",
            "stage",
            "train_loss",
            "val_loss",
            "val_loss_surface",
            "val_loss_diac",
            "val_acc_full",
            "val_acc_letter",
            "val_acc_diac",
            "lr",
            "steps_per_sec",
            "elapsed_seconds",
        ]
        self.csv_writer = csv.DictWriter(self.fh_csv, fieldnames=self.csv_fields, extrasaction="ignore")
        if not csv_exists:
            self.csv_writer.writeheader()

        if self.fh_shadow_csv:
            shadow_exists = os.path.exists(self.shadow_csv_path) and os.path.getsize(self.shadow_csv_path) > 0
            self.shadow_csv_writer = csv.DictWriter(self.fh_shadow_csv, fieldnames=self.csv_fields, extrasaction="ignore")
            if not shadow_exists:
                self.shadow_csv_writer.writeheader()
        else:
            self.shadow_csv_writer = None

        self._flush_sync()

    def _flush_sync(self):
        for fh in (self.fh_jsonl, self.fh_shadow_jsonl, self.fh_csv, self.fh_shadow_csv):
            if fh is None:
                continue
            try:
                fh.flush()
                if hasattr(os, "fsync"):
                    os.fsync(fh.fileno())
            except Exception:
                pass
        if hasattr(os, "sync"):
            try:
                os.sync()
            except Exception:
                pass

    def log_train_step(self, step: int, stage: str, loss: float, lr: float, steps_per_sec: float, elapsed: float):
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        rec = {
            "step": step,
            "timestamp": now_str,
            "stage": stage,
            "train_loss": round(loss, 5),
            "loss": round(loss, 5),
            "lr": lr,
            "steps_per_sec": round(steps_per_sec, 2),
            "elapsed_seconds": round(elapsed, 1),
        }
        line = json.dumps(rec) + "\n"
        self.fh_jsonl.write(line)
        if self.fh_shadow_jsonl:
            try:
                self.fh_shadow_jsonl.write(line)
            except Exception:
                pass

        self.csv_writer.writerow(rec)
        if self.shadow_csv_writer:
            try:
                self.shadow_csv_writer.writerow(rec)
            except Exception:
                pass

        self._flush_sync()
        self._update_summary({
            "current_step": step,
            "stage": stage,
            "train_loss": round(loss, 5),
            "lr": lr,
            "steps_per_sec": round(steps_per_sec, 2),
            "elapsed_seconds": round(elapsed, 1),
            "last_updated": now_str,
        })

    def log_val_step(self, step: int, stage: str, val_metrics: Dict, elapsed: float):
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        rec = {
            "step": step,
            "timestamp": now_str,
            "stage": stage,
            "val_loss": round(val_metrics["val_loss"], 5),
            "val_loss_surface": round(val_metrics.get("val_loss_surface", 0.0), 5),
            "val_loss_diac": round(val_metrics.get("val_loss_diac", 0.0), 5),
            "val_acc_full": round(val_metrics.get("val_acc_full", 0.0), 5),
            "val_acc_letter": round(val_metrics.get("val_acc_letter", 0.0), 5),
            "val_acc_diac": round(val_metrics.get("val_acc_diac", 0.0), 5),
            "elapsed_seconds": round(elapsed, 1),
        }
        line = json.dumps(rec) + "\n"
        self.fh_jsonl.write(line)
        if self.fh_shadow_jsonl:
            try:
                self.fh_shadow_jsonl.write(line)
            except Exception:
                pass

        self.csv_writer.writerow(rec)
        if self.shadow_csv_writer:
            try:
                self.shadow_csv_writer.writerow(rec)
            except Exception:
                pass

        self._flush_sync()
        self._update_summary({
            "current_step": step,
            "stage": stage,
            "val_loss": round(val_metrics["val_loss"], 5),
            "val_acc_full": round(val_metrics.get("val_acc_full", 0.0), 5),
            "val_acc_letter": round(val_metrics.get("val_acc_letter", 0.0), 5),
            "val_acc_diac": round(val_metrics.get("val_acc_diac", 0.0), 5),
            "elapsed_seconds": round(elapsed, 1),
            "last_validation_time": now_str,
        })

    def _update_summary(self, data: Dict):
        try:
            current = {}
            if os.path.exists(self.summary_path):
                try:
                    with open(self.summary_path, "r", encoding="utf-8") as f:
                        current = json.load(f)
                except Exception:
                    current = {}
            current.update(data)
            with open(self.summary_path, "w", encoding="utf-8") as f:
                json.dump(current, f, indent=2)
        except Exception:
            pass

    def close(self):
        self._flush_sync()
        for fh in (self.fh_jsonl, self.fh_shadow_jsonl, self.fh_csv, self.fh_shadow_csv):
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass


def train_pipeline(
    train_jsonl: Optional[str] = None,
    val_jsonl: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
    total_steps: Optional[int] = None,
    batch_size: Optional[int] = None,
    grad_accum: Optional[int] = None,
    lr: Optional[float] = None,
    seed: int = 42,
    resume: bool = True,
    eval_steps: Optional[int] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    lora_rank: Optional[int] = None,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    base_checkpoint: Optional[str] = None,
) -> None:
    """Run full ArabicWordBERT FDA-MLM training."""
    C.sync_with_tokenizer()
    _set_global_seeds(seed)

    train_path = train_jsonl or C.TRAIN_JSONL
    val_path = val_jsonl or C.VAL_JSONL
    ckpt_dir = checkpoint_dir or C.CHECKPOINT_DIR
    os.makedirs(ckpt_dir, exist_ok=True)

    steps_total = total_steps or C.TOTAL_STEPS
    b_size = batch_size or C.BATCH_SIZE
    g_accum = grad_accum or C.GRAD_ACCUM
    learning_rate = lr or C.LR

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 68)
    print("  ArabicWordBERT FDA-MLM Pre-Training")
    print(f"  Device: {device} | Vocab size: {C.VOCAB_SIZE:,} | Diac classes: {C.DIAC_CLASSES}")
    print(f"  Total Steps: {steps_total:,} | Batch Size: {b_size} x Accum: {g_accum}")
    print("=" * 68)

    train_ds = ArabicWordDataset(train_path, max_samples=max_train_samples)
    val_ds = ArabicWordDataset(val_path, max_samples=max_val_samples)

    train_collator = ArabicCollator(
        phase_fn=lambda s: get_phase(s, steps_total)
    )
    val_collator = ArabicCollator(
        phase_fn=lambda s: get_phase(s, steps_total),
        is_val=True,
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=b_size,
        shuffle=True,
        collate_fn=train_collator,
        num_workers=C.NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        generator=train_generator,
        worker_init_fn=_seed_worker,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=b_size,
        shuffle=False,
        collate_fn=lambda batch: batch,  # Collated in evaluate()
        num_workers=C.NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    model = ArabicWordBERTForPretraining(
        vocab_size=C.VOCAB_SIZE,
        diac_classes=C.DIAC_CLASSES,
        diac_id_min=C.DIAC_ID_MIN,
    ).to(device)

    if lora_rank is not None:
        if not base_checkpoint:
            raise ValueError("LoRA fine-tuning requires --base_checkpoint.")
        ckpt = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        model.to(device)
        from src.models.lora import apply_lora, mark_base_frozen

        replaced = apply_lora(
            model,
            r=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
        )
        if replaced == 0:
            raise RuntimeError("No target Linear modules were replaced with LoRA.")
        mark_base_frozen(model)
        for parameter in model.diac_head.parameters():
            parameter.requires_grad_(True)
        print(f"LoRA enabled: rank={lora_rank}, alpha={lora_alpha}, replaced={replaced} Linear modules")
        resume = False

    optimizer = _make_optimizer(model, lr=learning_rate)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=C.WARMUP,
        num_training_steps=steps_total,
    )
    scaler = _make_scaler(C.FP16 and device.type == "cuda")

    ckpt_latest = os.path.join(ckpt_dir, "latest_checkpoint.pt")
    ckpt_best = os.path.join(ckpt_dir, "best_model.pt")
    ckpt_stage1_best = os.path.join(ckpt_dir, "checkpoint_phase1_best.pt")
    ckpt_stage2_best = os.path.join(ckpt_dir, "checkpoint_phase2_best.pt")
    ckpt_stage3_best = os.path.join(ckpt_dir, "checkpoint_phase3_best.pt")

    start_step = 0
    best_val_loss = float("inf")
    best_val_loss_stage1 = float("inf")
    best_val_loss_stage2 = float("inf")
    best_val_loss_stage3 = float("inf")
    current_stage = get_curriculum_stage(0, steps_total)
    accum_elapsed = 0.0

    if resume:
        start_step, best_val_loss, current_stage, accum_elapsed = load_checkpoint(
            model, optimizer, scheduler, scaler, ckpt_latest
        )

    iter_loader = _infinite_loader(train_loader)
    optimizer.zero_grad(set_to_none=True)

    print(f"Model parameters: {model.num_parameters():,}")
    print(f"Starting training from step {start_step} ...")

    session_start_time = time.time()
    last_log_time = session_start_time

    logger = TrainingLogger(ckpt_dir)

    try:
        for step in range(start_step, steps_total):
            train_collator.set_step(step)
            step_loss = 0.0
    
            for _ in range(g_accum):
                raw_batch = next(iter_loader)
                batch = _move_batch(raw_batch, device)
    
                with _autocast(C.FP16 and device.type == "cuda"):
                    outputs = model(
                        token_ids=batch["token_ids"],
                        token_diacs=batch["token_diacs"],
                        attention_mask=batch["attention_mask"],
                        token_labels=batch["token_labels"],
                        diac_labels=batch["diac_labels"],
                    )
                    loss = outputs["loss"] / g_accum
    
                scaler.scale(loss).backward()
                step_loss += loss.item()
    
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    
            current_step = step + 1
    
            # Periodic logging
            log_every = 1 if steps_total <= 20 else 50
            if current_step % log_every == 0:
                now = time.time()
                elapsed_chunk = now - last_log_time
                last_log_time = now
                lr_cur = scheduler.get_last_lr()[0]
                stage = get_curriculum_stage(current_step, steps_total)
                steps_per_sec = log_every / max(0.001, elapsed_chunk)
                print(
                    f"Step {current_step:6d}/{steps_total:6d} | "
                    f"Loss: {step_loss:.4f} | "
                    f"LR: {lr_cur:.2e} | "
                    f"Stage: {stage} | "
                    f"Speed: {steps_per_sec:.1f} steps/s",
                    flush=True,
                )
                total_elapsed = accum_elapsed + (now - session_start_time)
                logger.log_train_step(
                    step=current_step,
                    stage=stage,
                    loss=step_loss,
                    lr=lr_cur,
                    steps_per_sec=steps_per_sec,
                    elapsed=total_elapsed,
                )
    
            # Evaluation & checkpointing
            if current_step % C.EVAL_EVERY == 0 or current_step == steps_total:
                total_elapsed = accum_elapsed + (time.time() - session_start_time)
                print(f"\n--- Validation at Step {current_step} ---", flush=True)
                n_eval = eval_steps if eval_steps is not None else (5 if device.type == "cpu" else 50)
                val_results = evaluate(
                    model=model,
                    val_loader=val_loader,
                    device=device,
                    val_collator=val_collator,
                    eval_steps=n_eval,
                    current_step=current_step,
                )
                v_loss = val_results["val_loss"]
                print(
                    f"Val Loss: {v_loss:.4f} (surface: {val_results['val_loss_surface']:.4f}, "
                    f"diac: {val_results['val_loss_diac']:.4f}) | "
                    f"Acc Cluster: {val_results['val_acc_full'] * 100:.1f}%, "
                    f"Letter: {val_results['val_acc_letter'] * 100:.1f}%, "
                    f"Diac: {val_results['val_acc_diac'] * 100:.1f}%\n",
                    flush=True,
                )
                stage = get_curriculum_stage(current_step, steps_total)
                logger.log_val_step(
                    step=current_step,
                    stage=stage,
                    val_metrics=val_results,
                    elapsed=total_elapsed,
                )
    
                stage = get_curriculum_stage(current_step, steps_total)
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    step=current_step,
                    best_val_loss=best_val_loss,
                    current_stage=stage,
                    path=ckpt_latest,
                    elapsed_seconds=total_elapsed,
                )
    
                # Stage-specific best model saving
                if "phase1" in stage:
                    if v_loss < best_val_loss_stage1:
                        best_val_loss_stage1 = v_loss
                        save_checkpoint(
                            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                            step=current_step, best_val_loss=best_val_loss_stage1, current_stage=stage,
                            path=ckpt_stage1_best, elapsed_seconds=total_elapsed,
                        )
                        print(f"[*] New best Stage 1 checkpoint saved: {best_val_loss_stage1:.4f}")
                elif "phase2" in stage:
                    if v_loss < best_val_loss_stage2:
                        best_val_loss_stage2 = v_loss
                        save_checkpoint(
                            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                            step=current_step, best_val_loss=best_val_loss_stage2, current_stage=stage,
                            path=ckpt_stage2_best, elapsed_seconds=total_elapsed,
                        )
                        print(f"[*] New best Stage 2 checkpoint saved: {best_val_loss_stage2:.4f}")
                elif "phase3" in stage:
                    if v_loss < best_val_loss_stage3:
                        best_val_loss_stage3 = v_loss
                        save_checkpoint(
                            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                            step=current_step, best_val_loss=best_val_loss_stage3, current_stage=stage,
                            path=ckpt_stage3_best, elapsed_seconds=total_elapsed,
                        )
                        # Also update best_model.pt
                        save_checkpoint(
                            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                            step=current_step, best_val_loss=best_val_loss_stage3, current_stage=stage,
                            path=ckpt_best, elapsed_seconds=total_elapsed,
                        )
                        print(f"[*] New best Stage 3 (Final Diacritizer) checkpoint saved: {best_val_loss_stage3:.4f}")
    
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        step=current_step,
                        best_val_loss=best_val_loss,
                        current_stage=stage,
                        path=ckpt_best,
                        elapsed_seconds=total_elapsed,
                    )
                    print(f"[*] New overall best validation loss achieved: {best_val_loss:.4f}")
    
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
    
    finally:
        logger.close()
    if lora_rank is not None:
        from src.models.lora import trainable_state_dict

        adapter_path = os.path.join(ckpt_dir, "lora_adapter.pt")
        torch.save(
            {
                "format": "fda-hadith-lora-v1",
                "base_checkpoint": os.path.abspath(base_checkpoint),
                "rank": lora_rank,
                "alpha": lora_alpha,
                "dropout": lora_dropout,
                "trainable_state_dict": trainable_state_dict(model),
            },
            adapter_path,
        )
        print(f"LoRA adapter saved to: {adapter_path}")
    print("\nTraining completed successfully!")


def dry_run(total_steps: int = 20, **kwargs):
    """Convenience function for smoke-testing the pre-training pipeline with zero RAM bloat."""
    return train_pipeline(
        total_steps=total_steps,
        batch_size=kwargs.get("batch_size", 2),
        grad_accum=kwargs.get("grad_accum", 1),
        eval_steps=kwargs.get("eval_steps", 2),
        max_train_samples=kwargs.get("max_train_samples", 200),
        max_val_samples=kwargs.get("max_val_samples", 50),
        resume=False,
    )


def train(**kwargs):
    """Alias for train_pipeline for notebook compatibility."""
    return train_pipeline(**kwargs)


def main():
    parser = argparse.ArgumentParser(description="Train ArabicWordBERT FDA-MLM")
    parser.add_argument("--train_jsonl", default=C.TRAIN_JSONL)
    parser.add_argument("--val_jsonl", default=C.VAL_JSONL)
    parser.add_argument("--checkpoint_dir", default=C.CHECKPOINT_DIR)
    parser.add_argument("--total_steps", type=int, default=C.TOTAL_STEPS)
    parser.add_argument("--batch_size", type=int, default=C.BATCH_SIZE)
    parser.add_argument("--grad_accum", type=int, default=C.GRAD_ACCUM)
    parser.add_argument("--lr", type=float, default=C.LR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--from_scratch", action="store_true", help="Start training from scratch, ignoring existing checkpoints")
    parser.add_argument("--dry_run", action="store_true", help="Run a quick smoke test")
    parser.add_argument("--eval_steps", type=int, default=None, help="Number of eval batches to evaluate")
    parser.add_argument("--lora_rank", type=int, default=None, help="Enable LoRA with this rank")
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--base_checkpoint", default=None, help="Base checkpoint required for LoRA fine-tuning")
    args = parser.parse_args()

    if args.dry_run:
        dry_run(total_steps=args.total_steps if args.total_steps != C.TOTAL_STEPS else 3,
                batch_size=args.batch_size if args.batch_size != C.BATCH_SIZE else 2,
                eval_steps=args.eval_steps or 2)
        return

    train_pipeline(
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        checkpoint_dir=args.checkpoint_dir,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        seed=args.seed,
        resume=(not args.from_scratch),
        eval_steps=args.eval_steps,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        base_checkpoint=args.base_checkpoint,
    )


if __name__ == "__main__":
    main()
