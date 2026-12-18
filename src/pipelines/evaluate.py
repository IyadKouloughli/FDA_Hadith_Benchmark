"""Evaluation pipeline for ArabicWordBERT FDA-MLM.

Evaluates trained checkpoints on test or cross-domain datasets.
Dynamically adapts vocabulary, diacritic set, and case-ending IDs from config and tokenizer metadata.

Metrics:
  - Surface Perplexity & Diacritic Perplexity
  - Full-Cluster Accuracy (both surface + diacritic head correct)
  - Letter-Only Accuracy (surface head correct)
  - Diacritic-Only Accuracy (diacritic head correct)
  - Case-Ending Accuracy (predicted case ending vs gold)
  - Top-5 & Top-10 Surface Accuracy
"""

import argparse
import json
import math
import os
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer as HFTokenizer

from src.core import config as C
from src.data.dataset import ArabicCollator, ArabicWordDataset, get_word_groups
from src.models.wordbert import ArabicWordBERTForPretraining


def set_seed(seed: int = 42) -> None:
    """Ensure deterministic evaluation."""
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate_checkpoint(
    checkpoint_path: Optional[str] = None,
    test_jsonl: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    batch_size: int = 32,
    eval_samples: Optional[int] = None,
    output_json: Optional[str] = None,
    device_name: Optional[str] = None,
    seed: int = 42,
    domain_name: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run full evaluation suite on a test JSONL file."""
    set_seed(seed)
    C.sync_with_tokenizer(tokenizer_path)

    # ── Support backward-compatible keyword argument aliases ──
    ckpt_path = (
        checkpoint_path
        or kwargs.get("ckpt_path")
        or kwargs.get("checkpoint")
        or C.CKPT_BEST
    )
    if not os.path.isfile(ckpt_path):
        # Fallback to latest_checkpoint if best_model doesn't exist
        fallback_latest = os.path.join(os.path.dirname(ckpt_path), "latest_checkpoint.pt")
        if os.path.isfile(fallback_latest):
            print(f"Notice: '{ckpt_path}' not found, falling back to '{fallback_latest}'")
            ckpt_path = fallback_latest

    # Resolve samples limit
    max_eval = (
        eval_samples
        if eval_samples is not None
        else (kwargs.get("max_samples") or kwargs.get("limit") or kwargs.get("num_samples"))
    )

    # Resolve dataset split or path
    test_path = test_jsonl or kwargs.get("test_path") or kwargs.get("data_path")
    if test_path is None:
        split_name = kwargs.get("split_name", "test")
        if split_name:
            s_low = str(split_name).lower()
            if "val" in s_low:
                test_path = C.VAL_JSONL
            elif "train" in s_low:
                test_path = C.TRAIN_JSONL
            else:
                test_path = C.TEST_JSONL
        else:
            test_path = C.TEST_JSONL

    tok_path = tokenizer_path or kwargs.get("tok_path") or C.UNIFIED_TOKENIZER_PATH

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not os.path.isfile(test_path):
        raise FileNotFoundError(f"Test dataset not found: {test_path}")
    if not os.path.isfile(tok_path):
        raise FileNotFoundError(f"Tokenizer not found: {tok_path}")

    # Auto-resolve raw dataset paths to their pre-encoded JSONL versions if available
    if not test_path.endswith("_encoded.jsonl"):
        base_dir = os.path.dirname(test_path)
        base_name = os.path.basename(test_path).split(".")[0]
        candidates = [
            os.path.join(base_dir, f"{base_name}_encoded.jsonl"),
            os.path.join(base_dir, f"{base_name.replace('_preprocessed', '')}_encoded.jsonl"),
        ]
        for cand in candidates:
            if os.path.isfile(cand):
                print(f"Auto-resolved raw dataset to encoded version: {cand}")
                test_path = cand
                break

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    domain_title = domain_name or os.path.basename(test_path)
    print(f"Evaluating ArabicWordBERT on {device} [{domain_title}]")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Vocab size: {C.VOCAB_SIZE:,} | Diacritic classes: {C.DIAC_CLASSES}")

    hf_tok = HFTokenizer.from_file(tok_path)
    dataset = ArabicWordDataset(test_path, max_samples=max_eval)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=ArabicCollator(phase_fn=None),
        shuffle=False,
    )

    # Load model
    model = ArabicWordBERTForPretraining(
        vocab_size=C.VOCAB_SIZE,
        diac_classes=C.DIAC_CLASSES,
        diac_id_min=C.DIAC_ID_MIN,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    step_info = ckpt.get("step", "unknown")
    best_loss = ckpt.get("best_val_loss", "unknown")
    print(f"Loaded checkpoint step: {step_info} (best val loss: {best_loss})")
    print(f"Total test sentences: {len(dataset):,}")

    special_ids = {C.PAD_ID, C.CLS_ID, C.SEP_ID, C.SPACE_ID}
    case_diac_ids = set(C.CASE_DIAC_IDS)

    total_tokens = 0
    top1_surf = 0
    top5_surf = 0
    top10_surf = 0
    full_cluster = 0
    letter_only = 0
    diac_only = 0

    # Multi-slot metrics
    diac_slot_correct = 0
    diac_slot_total = 0
    slot0_diac_correct = 0
    slot0_diac_total = 0
    token_diac_correct = 0
    token_diac_total = 0

    # Case-ending metrics (strictly word-final)
    case_correct = 0
    case_total = 0

    with torch.no_grad():
        for batch in loader:
            token_ids = batch["token_ids"].to(device)
            token_diacs = batch["token_diacs"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            B, L = token_ids.shape

            outputs = model(
                token_ids=token_ids,
                token_diacs=token_diacs,
                attention_mask=attn_mask,
            )

            diac_lens = batch["diac_lengths"].to(device)
            token_logits = outputs["token_logits"]  # [B, L, VOCAB_SIZE]
            diac_logits = outputs["diac_logits"]    # [B, L, S, DIAC_CLASSES] or [B, L, DIAC_CLASSES]

            top1_surf_pred = token_logits.argmax(dim=-1)
            top5_surf_pred = token_logits.topk(5, dim=-1).indices
            top10_surf_pred = token_logits.topk(10, dim=-1).indices

            if diac_logits.dim() == 4:
                pred_diac_raw = diac_logits.argmax(dim=-1) + C.DIAC_ID_MIN  # [B, L, S]
            else:
                pred_diac_raw = diac_logits.argmax(dim=-1).unsqueeze(-1) + C.DIAC_ID_MIN

            has_word_ids = ("word_ids" in batch and batch["word_ids"] is not None)

            for b in range(B):
                tids_b = token_ids[b].tolist()
                wids_b = batch["word_ids"][b].tolist() if has_word_ids else None
                word_groups = get_word_groups(tids_b, wids_b)

                # Identify word-final token positions and their last character slot index
                word_end_tokens: Dict[int, int] = {}
                for grp in word_groups:
                    if not grp:
                        continue
                    last_tok_pos = grp[-1]
                    nd_last = int(diac_lens[b, last_tok_pos].item())
                    if nd_last > 0:
                        word_end_tokens[last_tok_pos] = nd_last - 1

                for pos in range(L):
                    tid = int(token_ids[b, pos].item())
                    if tid in special_ids:
                        continue

                    total_tokens += 1
                    surf_ok = (int(top1_surf_pred[b, pos].item()) == tid)
                    if surf_ok:
                        top1_surf += 1
                    if tid in top5_surf_pred[b, pos].tolist():
                        top5_surf += 1
                    if tid in top10_surf_pred[b, pos].tolist():
                        top10_surf += 1

                    nd = int(diac_lens[b, pos].item())
                    token_all_slots_ok = True

                    # 1. Slot-0 metric (canonical baseline comparison)
                    if nd > 0:
                        true_diac0 = int(token_diacs[b, pos, 0].item())
                        pred_diac0 = int(pred_diac_raw[b, pos, 0].item())
                        if C.DIAC_ID_MIN <= true_diac0 <= C.DIAC_ID_MAX:
                            slot0_diac_total += 1
                            if pred_diac0 == true_diac0:
                                slot0_diac_correct += 1

                    # 2. All-slots metric across character slots of this token
                    for s in range(nd):
                        true_diac = int(token_diacs[b, pos, s].item())
                        pred_diac = int(pred_diac_raw[b, pos, s].item())
                        if true_diac < C.DIAC_ID_MIN or true_diac > C.DIAC_ID_MAX:
                            continue

                        diac_slot_total += 1
                        slot_ok = (pred_diac == true_diac)
                        if slot_ok:
                            diac_slot_correct += 1
                        else:
                            token_all_slots_ok = False

                    # 3. Full-token diacritic accuracy
                    if nd > 0:
                        token_diac_total += 1
                        if token_all_slots_ok:
                            token_diac_correct += 1

                    # 4. Case-ending check strictly on the final character slot of a WORD
                    if pos in word_end_tokens:
                        last_c_idx = word_end_tokens[pos]
                        true_case_raw = int(token_diacs[b, pos, last_c_idx].item())
                        pred_case_raw = int(pred_diac_raw[b, pos, last_c_idx].item())
                        if true_case_raw in case_diac_ids:
                            case_total += 1
                            if pred_case_raw == true_case_raw:
                                case_correct += 1

                    if surf_ok:
                        letter_only += 1
                    if token_all_slots_ok and nd > 0:
                        diac_only += 1
                    if surf_ok and token_all_slots_ok and nd > 0:
                        full_cluster += 1

    n_tok = max(1, total_tokens)
    results = {
        "step": step_info,
        "total_evaluated_tokens": total_tokens,
        "full_cluster_accuracy": full_cluster / n_tok,
        "letter_only_accuracy": letter_only / n_tok,
        "diacritic_only_accuracy": diac_only / n_tok,
        "token_diac_accuracy": token_diac_correct / max(1, token_diac_total),
        "top1_surface_accuracy": top1_surf / n_tok,
        "top5_surface_accuracy": top5_surf / n_tok,
        "top10_surface_accuracy": top10_surf / n_tok,
        "diac_slot_accuracy": diac_slot_correct / max(1, diac_slot_total),
        "diac_slot0_accuracy": slot0_diac_correct / max(1, slot0_diac_total),
        "case_ending_accuracy": case_correct / max(1, case_total),
        "case_ending_count": case_total,
    }

    domain_title = domain_name or os.path.basename(test_path)
    print("\n" + "=" * 65)
    print(f"      ArabicWordBERT FDA-MLM: {domain_title}")
    print("=" * 65)
    print(f"  Full-cluster Top-1 Accuracy : {results['full_cluster_accuracy'] * 100:.2f}%")
    print(f"  Letter-only Top-1 Accuracy  : {results['letter_only_accuracy'] * 100:.2f}%")
    print(f"  Diacritic-only Top-1 Acc    : {results['diacritic_only_accuracy'] * 100:.2f}%")
    print(f"  Token Diacritic Accuracy    : {results['token_diac_accuracy'] * 100:.2f}%")
    print(f"  Top-1 Surface Accuracy      : {results['top1_surface_accuracy'] * 100:.2f}%")
    print(f"  Top-5 Surface Accuracy      : {results['top5_surface_accuracy'] * 100:.2f}%")
    print(f"  Top-10 Surface Accuracy     : {results['top10_surface_accuracy'] * 100:.2f}%")
    print(f"  Diac Slot Accuracy (All)    : {results['diac_slot_accuracy'] * 100:.2f}%")
    print(f"  Diac Slot-0 Accuracy        : {results['diac_slot0_accuracy'] * 100:.2f}%")
    print(f"  Case-Ending Accuracy        : {results['case_ending_accuracy'] * 100:.2f}% (over {case_total:,} word-endings)")
    print("=" * 62)

    out_file = output_json or os.path.join(C.CHECKPOINT_DIR, "eval_results_fda.json")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {out_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate ArabicWordBERT FDA-MLM")
    parser.add_argument("--checkpoint", default=C.CKPT_BEST)
    parser.add_argument("--test_jsonl", default=C.TEST_JSONL)
    parser.add_argument("--tokenizer_path", default=C.UNIFIED_TOKENIZER_PATH)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_samples", type=int, default=None)
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--domain_name", default=None)
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        test_jsonl=args.test_jsonl,
        tokenizer_path=args.tokenizer_path,
        batch_size=args.batch_size,
        eval_samples=args.eval_samples,
        output_json=args.output_json,
        seed=args.seed,
        domain_name=args.domain_name,
    )


if __name__ == "__main__":
    main()
