"""Official DER and WER Benchmark Evaluation for ArabicWordBERT FDA-MLM on Tashkeela.

Calculates:
  1. DER (Diacritic Error Rate with Case Ending)
  2. DER-NC (Diacritic Error Rate without Case Ending)
  3. WER (Word Error Rate with Case Ending)
  4. WER-NC (Word Error Rate without Case Ending)
  5. Mismatches (Levenshtein surface integrity via xer.wer)

Uses the exact Levenshtein alignment metrics from the CATT paper (Alasmary et al., 2024 / ACL).
"""

import argparse
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
CATT_DIR = os.path.join(PARENT_DIR, "catt")

if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if CATT_DIR not in sys.path:
    sys.path.insert(0, CATT_DIR)

from src.core import config as C
from src.pipelines.diacritize import diacritize, load_fda_model
from tashkeel_tokenizer import TashkeelTokenizer
import xer


def split_into_clauses(text: str, max_words: int = 60) -> List[str]:
    """Split long sentence into smaller clauses at punctuation delimiters to stay well within max length."""
    words = text.strip().split()
    if len(words) <= max_words:
        return [text.strip()]

    chunks = []
    current_chunk = []
    for word in words:
        current_chunk.append(word)
        has_punct = any(word.endswith(p) for p in [".", "،", "؛", "!", "؟", ":", "\n"])
        if (has_punct and len(current_chunk) >= 25) or len(current_chunk) >= max_words:
            chunks.append(" ".join(current_chunk))
            current_chunk = []

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def diacritize_sentence(text: str, model, tok, device="cpu") -> str:
    clauses = split_into_clauses(text, max_words=60)
    if len(clauses) == 1:
        return diacritize(clauses[0], checkpoint_path=None, tokenizer_path=None, device=device, model=model, tokenizer=tok)
    diac_clauses = [diacritize(c, checkpoint_path=None, tokenizer_path=None, device=device, model=model, tokenizer=tok) for c in clauses]
    return " ".join(diac_clauses)


def score_dataset(
    dataset_name: str,
    raw_file: str,
    gt_file: str,
    out_file: str,
    model,
    tok,
    tokenizer_catt: TashkeelTokenizer,
    limit: Optional[int] = None,
    device: str = "cpu",
) -> Dict[str, any]:
    print("=" * 80)
    print(f"  BENCHMARK: {dataset_name}")
    print("=" * 80)

    with open(raw_file, "r", encoding="utf-8") as f:
        raw_lines = [l.strip() for l in f.readlines() if l.strip()]
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_lines = [l.strip() for l in f.readlines() if l.strip()]

    assert len(raw_lines) == len(gt_lines), f"Line mismatch: {len(raw_lines)} vs {len(gt_lines)}"

    if limit and limit > 0:
        raw_lines = raw_lines[:limit]
        gt_lines = gt_lines[:limit]

    print(f"Running inference on {len(raw_lines)} sentences...")
    t0 = time.time()
    pred_lines = []

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    for idx, raw_line in enumerate(raw_lines):
        pred_line = diacritize_sentence(raw_line, model=model, tok=tok, device=device)
        pred_lines.append(pred_line)
        if (idx + 1) % 50 == 0 or (idx + 1) == len(raw_lines):
            elapsed = time.time() - t0
            avg_sec = elapsed / (idx + 1)
            rem = avg_sec * (len(raw_lines) - (idx + 1))
            print(f"  Processed {idx + 1:4d}/{len(raw_lines):4d} sentences | Speed: {avg_sec:.3f} s/sent | Elapsed: {elapsed:.1f}s | Rem: {rem:.1f}s", flush=True)

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        for pl in pred_lines:
            f.write(pl + "\n")

    print("\nComputing metrics via CATT TashkeelTokenizer (kaldialign edit distance)...")

    def run_scoring(case_ending: bool) -> Tuple[float, float, int]:
        total_der_dist = 0
        total_der_len = 0
        total_wer_dist = 0
        total_wer_len = 0
        mismatches = 0

        for ref, hyp in zip(gt_lines, pred_lines):
            ref_clean = tokenizer_catt.clean_text(ref)
            hyp_clean = tokenizer_catt.clean_text(hyp)
            ref_text = tokenizer_catt.remove_tashkeel(ref_clean).replace("آ", "ا").replace("إ", "ا").replace("أ", "ا").strip()
            hyp_text = tokenizer_catt.remove_tashkeel(hyp_clean).replace("آ", "ا").replace("إ", "ا").replace("أ", "ا").strip()

            if ref_text != "":
                wer_err = xer.wer(ref_text, hyp_text)["Error Rate"]
                if wer_err > 1:
                    mismatches += 1

            der_res = tokenizer_catt.compute_der(ref_clean, hyp_clean, case_ending=case_ending)
            wer_res = tokenizer_catt.compute_wer(ref_clean, hyp_clean, case_ending=case_ending)

            total_der_dist += der_res["distance"]
            total_der_len += der_res["ref_length"]
            total_wer_dist += wer_res["distance"]
            total_wer_len += wer_res["ref_length"]

        der = (total_der_dist / max(1, total_der_len)) * 100.0
        wer = (total_wer_dist / max(1, total_wer_len)) * 100.0
        return der, wer, mismatches

    der_ce, wer_ce, mismatches_ce = run_scoring(case_ending=True)
    der_no_ce, wer_no_ce, _ = run_scoring(case_ending=False)

    print("\nRESULTS FOR " + dataset_name + ":")
    print(f"  - DER (With Case Ending)    : {der_ce:6.3f}%")
    print(f"  - WER (With Case Ending)    : {wer_ce:6.3f}%")
    print(f"  - DER (Without Case Ending) : {der_no_ce:6.3f}%")
    print(f"  - WER (Without Case Ending) : {wer_no_ce:6.3f}%")
    print(f"  - Mismatched samples        : {mismatches_ce} / {len(raw_lines)}")
    print("-" * 80 + "\n")

    return {
        "dataset": dataset_name,
        "sentences": len(raw_lines),
        "der_ce": der_ce,
        "wer_ce": wer_ce,
        "der_no_ce": der_no_ce,
        "wer_no_ce": wer_no_ce,
        "mismatches": mismatches_ce,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate FDA-MLM on Tashkeela Benchmarks")
    parser.add_argument("--benchmark", type=str, default="all", choices=["in_domain", "tashkeela", "catt", "wikinews", "catt_paper", "all"])
    parser.add_argument("--limit", "--max_samples", dest="limit", type=int, default=None)
    parser.add_argument("--ckpt", "--checkpoint", dest="ckpt", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ckpt_path = args.ckpt or C.CKPT_BEST
    tok_path = C.UNIFIED_TOKENIZER_PATH
    out_dir = C.OUTPUTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 80)
    print("   ARABICWORDBERT FDA: BENCHMARK SUITE")
    print("=" * 80)
    print(f"Checkpoint : {ckpt_path}")
    print(f"Tokenizer  : {tok_path}")
    print(f"Device     : {args.device}")

    model, tok = load_fda_model(checkpoint_path=ckpt_path, tokenizer_path=tok_path, device=args.device)
    tokenizer_catt = TashkeelTokenizer()

    datasets = []
    # 1. WikiNews Benchmark Dataset (2017)
    if args.benchmark in ["wikinews", "catt_paper", "all"]:
        wn_raw = os.path.join(CATT_DIR, "benchmarking", "all_models_WikiNews_data", "WikiNews_data_gt_no_tashkeel.txt")
        wn_gt = os.path.join(CATT_DIR, "benchmarking", "all_models_WikiNews_data", "WikiNews_data_gt.txt")
        if os.path.exists(wn_raw):
            datasets.append(("WikiNews Benchmark (2017 News)", wn_raw, wn_gt, os.path.join(out_dir, "WikiNews_FDA_pred.txt")))

    # 2. CATT Benchmark Dataset (2024)
    if args.benchmark in ["catt", "catt_paper", "all"]:
        catt_raw = os.path.join(CATT_DIR, "benchmarking", "all_models_CATT_data", "CATT_data_gt_no_tashkeel.txt")
        catt_gt = os.path.join(CATT_DIR, "benchmarking", "all_models_CATT_data", "CATT_data_gt.txt")
        if os.path.exists(catt_raw):
            datasets.append(("CATT Benchmark (2024 News)", catt_raw, catt_gt, os.path.join(out_dir, "CATT_FDA_pred.txt")))

    # 3. In-Domain Benchmark Tests
    in_domain_tests = [
        ("Quran In-Domain Test", os.path.join(CURRENT_DIR, "eval_datasets", "quran_test_raw.txt"), os.path.join(CURRENT_DIR, "eval_datasets", "quran_test_gold.txt"), "Quran_FDA_pred.txt"),
        ("Hadith In-Domain Test", os.path.join(CURRENT_DIR, "eval_datasets", "hadith_test_raw.txt"), os.path.join(CURRENT_DIR, "eval_datasets", "hadith_test_gold.txt"), "Hadith_FDA_pred.txt"),
        ("Hadith+Quran In-Domain Test", os.path.join(CURRENT_DIR, "eval_datasets", "in_domain_test_raw.txt"), os.path.join(CURRENT_DIR, "eval_datasets", "in_domain_test_gold.txt"), "HQ_FDA_pred.txt"),
        ("Tashkeela In-Domain Test", os.path.join(CURRENT_DIR, "eval_datasets", "tashkeela_test_raw.txt"), os.path.join(CURRENT_DIR, "eval_datasets", "tashkeela_test_gold.txt"), "Tashkeela_FDA_pred.txt"),
    ]
    if args.benchmark in ["in_domain", "tashkeela", "all"]:
        for d_name, r_path, g_path, out_name in in_domain_tests:
            if os.path.exists(r_path) and os.path.exists(g_path):
                datasets.append((d_name, r_path, g_path, os.path.join(out_dir, out_name)))

    results = []
    for title, r_file, g_file, o_file in datasets:
        res = score_dataset(title, r_file, g_file, o_file, model, tok, tokenizer_catt, limit=args.limit, device=args.device)
        results.append(res)

    print("=" * 80)
    print("                    FINAL BENCHMARK COMPARISON TABLE")
    print("=" * 80)
    print(f"{'Benchmark':<28} | {'Sentences':<10} | {'DER (CE)':<10} | {'WER (CE)':<10} | {'DER (No CE)':<12} | {'WER (No CE)':<12}")
    print("-" * 80)
    for r in results:
        print(f"{r['dataset']:<28} | {r['sentences']:<10} | {r['der_ce']:6.3f}%    | {r['wer_ce']:6.3f}%    | {r['der_no_ce']:6.3f}%      | {r['wer_no_ce']:6.3f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
