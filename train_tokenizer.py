"""train_tokenizer.py
==================
Trains OUR EXACT Unified FDA BPE Tokenizer dynamically from dual streams
(surface stream + diacritic stream), exactly as in FDA_MLM_Position_Aware_Concat_Proj.

Pipeline:
  1. Factorize preprocessed text into:
     - Surface stream (train_surface.txt): base characters only, no diacritics.
     - Diacritic stream (train_diacs.txt): aligned diacritic IDs, words separated by '|'.
  2. Dynamically discover all unique diacritics present in the diacritic stream.
     - DIAC_NONE ('∅') always occupies the first slot (ID 7).
     - Only diacritic combinations that actually appear in the corpus are assigned IDs.
     - Automatically sets dynamic DIAC_CLASSES (e.g. 15).
  3. Dynamically discover all unique Arabic characters from the surface stream.
  4. Train BPE merges strictly on the surface stream up to VOCAB_SIZE (32,000).
  5. Remap vocabulary to enforce exact FDA token ordering:
     - IDs 0..6: Special tokens ([PAD], [UNK], [CLS], [SEP], [MASK], [MASK_DIAC], [SPACE])
     - IDs 7..7+N_diac-1: Discovered diacritic classes (Vocab B)
     - IDs 7+N_diac..: Unique surface characters
     - Remainder: BPE merges
  6. Export unified_tokenizer_bpe.json and dynamic tokenizer_metadata.json.
"""

import os
import sys
import json
import re
import time
from collections import Counter
from typing import Dict, List, Set, Tuple

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "[MASK_DIAC]",
    "[SPACE]",
]

DIAC_NONE = "∅"

# Unicode Diacritic Codepoints
DIAC_FATHA = "\u064E"           # َ
DIAC_DAMMA = "\u064F"           # ُ
DIAC_KASRA = "\u0650"           # ِ
DIAC_SUKUN = "\u0652"           # ْ
DIAC_SHADDA = "\u0651"          # ّ
DIAC_TANWIN_FATH = "\u064B"     # ً
DIAC_TANWIN_DAMM = "\u064C"     # ٌ
DIAC_TANWIN_KASR = "\u064D"     # ٍ
DIAC_SUPERSCRIPT_A = "\u0670"   # ٰ

DIACRITICS_SET = {
    DIAC_FATHA, DIAC_DAMMA, DIAC_KASRA, DIAC_SUKUN,
    DIAC_SHADDA, DIAC_TANWIN_FATH, DIAC_TANWIN_DAMM,
    DIAC_TANWIN_KASR, DIAC_SUPERSCRIPT_A,
}

PRESPLIT_ID_TO_SYM = {
    6: DIAC_NONE,
    7: DIAC_FATHA,
    8: DIAC_DAMMA,
    9: DIAC_KASRA,
    10: DIAC_SUKUN,
    11: DIAC_SHADDA,
    12: DIAC_TANWIN_FATH,
    13: DIAC_TANWIN_DAMM,
    14: DIAC_TANWIN_KASR,
    15: DIAC_SUPERSCRIPT_A,
    16: DIAC_SHADDA + DIAC_FATHA,
    17: DIAC_SHADDA + DIAC_DAMMA,
    18: DIAC_SHADDA + DIAC_KASRA,
    19: DIAC_SHADDA + DIAC_TANWIN_FATH,
    20: DIAC_SHADDA + DIAC_TANWIN_DAMM,
    21: DIAC_SHADDA + DIAC_TANWIN_KASR,
}

COMBO_NAMES = {
    DIAC_NONE: "none",
    DIAC_FATHA: "fatha",
    DIAC_DAMMA: "damma",
    DIAC_KASRA: "kasra",
    DIAC_SUKUN: "sukun",
    DIAC_SHADDA: "shadda",
    DIAC_TANWIN_FATH: "tanwin_fath",
    DIAC_TANWIN_DAMM: "tanwin_damm",
    DIAC_TANWIN_KASR: "tanwin_kasr",
    DIAC_SUPERSCRIPT_A: "superscript_alef",
    DIAC_SHADDA + DIAC_FATHA: "shadda_fatha",
    DIAC_SHADDA + DIAC_DAMMA: "shadda_damma",
    DIAC_SHADDA + DIAC_KASRA: "shadda_kasra",
    DIAC_SHADDA + DIAC_TANWIN_FATH: "shadda_tanwin_fath",
    DIAC_SHADDA + DIAC_TANWIN_DAMM: "shadda_tanwin_damm",
    DIAC_SHADDA + DIAC_TANWIN_KASR: "shadda_tanwin_kasr",
}

CASE_ENDING_SYMBOLS = {
    DIAC_FATHA, DIAC_DAMMA, DIAC_KASRA, DIAC_SUKUN,
    DIAC_TANWIN_FATH, DIAC_TANWIN_DAMM, DIAC_TANWIN_KASR,
}

_COMBO_TO_ID: Dict[frozenset, int] = {
    frozenset(): 6,   # none
    frozenset({DIAC_FATHA}): 7,
    frozenset({DIAC_DAMMA}): 8,
    frozenset({DIAC_KASRA}): 9,
    frozenset({DIAC_SUKUN}): 10,
    frozenset({DIAC_SHADDA}): 11,
    frozenset({DIAC_TANWIN_FATH}): 12,
    frozenset({DIAC_TANWIN_DAMM}): 13,
    frozenset({DIAC_TANWIN_KASR}): 14,
    frozenset({DIAC_SUPERSCRIPT_A}): 15,
    frozenset({DIAC_SHADDA, DIAC_FATHA}): 16,
    frozenset({DIAC_SHADDA, DIAC_DAMMA}): 17,
    frozenset({DIAC_SHADDA, DIAC_KASRA}): 18,
    frozenset({DIAC_SHADDA, DIAC_TANWIN_FATH}): 19,
    frozenset({DIAC_SHADDA, DIAC_TANWIN_DAMM}): 20,
    frozenset({DIAC_SHADDA, DIAC_TANWIN_KASR}): 21,
    frozenset({DIAC_SHADDA, DIAC_SUPERSCRIPT_A}): 11,
}

SKIP_CHARS = set(" \t\n\r|")


def presplit_word(word: str) -> Tuple[str, List[int]]:
    """Factorizes one Arabic word into:
      surface  - base letters only (no diacritics)
      diac_ids - one aligned diacritic ID per base character
    """
    surface_chars = []
    diac_ids = []
    current_diacs = []

    for c in word:
        if c in DIACRITICS_SET:
            current_diacs.append(c)
        else:
            if surface_chars:
                diac_ids.append(_COMBO_TO_ID.get(frozenset(current_diacs), 6))
                current_diacs = []
            surface_chars.append(c)

    if surface_chars:
        diac_ids.append(_COMBO_TO_ID.get(frozenset(current_diacs), 6))

    return "".join(surface_chars), diac_ids


def create_dual_streams(
    preprocessed_path: str,
    surface_path: str,
    diacs_path: str,
    max_lines: int = None,
) -> int:
    """Creates parallel surface and diacritic stream files from preprocessed corpus."""
    print(f"[+] Creating dual streams from: {preprocessed_path}")
    print(f"    Surface -> {surface_path}")
    print(f"    Diacs   -> {diacs_path}")
    t0 = time.time()
    count = 0

    with open(preprocessed_path, "r", encoding="utf-8") as f_in, \
         open(surface_path, "w", encoding="utf-8") as f_surf, \
         open(diacs_path, "w", encoding="utf-8") as f_diac:
        for line in f_in:
            words = line.strip().split()
            if not words:
                continue

            surf_words = []
            diac_word_strs = []

            for w in words:
                s_word, d_ids = presplit_word(w)
                if s_word:
                    surf_words.append(s_word)
                    diac_word_strs.append(" ".join(str(i) for i in d_ids))

            if surf_words:
                f_surf.write(" ".join(surf_words) + "\n")
                f_diac.write(" | ".join(diac_word_strs) + "\n")
                count += 1
                if max_lines and count >= max_lines:
                    break

            if count % 200_000 == 0 and count > 0:
                print(f"    Processed {count:,} lines into dual streams in {time.time()-t0:.1f}s...")

    print(f"[+] Dual stream extraction completed: {count:,} lines in {time.time()-t0:.1f}s.")
    return count


def discover_unique_diacritics(diacs_path: str) -> Tuple[List[str], Dict[int, int]]:
    """Scans the diacritic stream to discover ONLY the diacritics that actually appear."""
    print(f"[+] Scanning diacritic stream: {diacs_path}")
    counts: Counter[int] = Counter()
    with open(diacs_path, "r", encoding="utf-8") as f:
        for line in f:
            for word in line.strip().split("|"):
                for token in word.strip().split():
                    try:
                        pid = int(token)
                        if pid in PRESPLIT_ID_TO_SYM:
                            counts[pid] += 1
                    except ValueError:
                        continue

    # Order: DIAC_NONE (6) first, then sorted by presplit ID
    present_pids = [pid for pid in sorted(counts.keys()) if pid in PRESPLIT_ID_TO_SYM]
    if 6 in present_pids:
        present_pids.remove(6)

    ordered_pids = [6] + present_pids
    unique_symbols = [PRESPLIT_ID_TO_SYM[pid] for pid in ordered_pids]

    diac_start_id = len(SPECIAL_TOKENS)
    presplit_to_unified: Dict[int, int] = {}
    for idx, pid in enumerate(ordered_pids):
        presplit_to_unified[pid] = diac_start_id + idx

    print(f"[+] Discovered {len(unique_symbols)} unique diacritic classes from stream:")
    for sym, pid in zip(unique_symbols, ordered_pids):
        print(f"    Presplit ID {pid:2d} -> Unified ID {presplit_to_unified[pid]:2d} ({COMBO_NAMES.get(sym, sym):<18}): {counts[pid]:,} occurrences")

    return unique_symbols, presplit_to_unified


def discover_surface_characters(surface_path: str) -> List[str]:
    """Extracts all unique characters from the surface stream sorted by frequency."""
    print(f"[+] Scanning surface stream for unique characters: {surface_path}")
    counts: Counter[str] = Counter()
    with open(surface_path, "r", encoding="utf-8") as f:
        for line in f:
            for ch in line:
                if ch not in SKIP_CHARS:
                    counts[ch] += 1
    sorted_chars = [ch for ch, _ in sorted(counts.items(), key=lambda x: (-x[1], ord(x[0])))]
    print(f"[+] Discovered {len(sorted_chars)} unique surface characters.")
    return sorted_chars


def train_fda_tokenizer(
    preprocessed_train_path: str,
    output_dir: str,
    vocab_size: int = 32_000,
    max_train_lines: int = None,
) -> Dict:
    """Trains the FDA BPE Tokenizer from scratch dynamically from dual streams."""
    os.makedirs(output_dir, exist_ok=True)
    out_tok_path = os.path.join(output_dir, "unified_tokenizer_bpe.json")
    out_meta_path = os.path.join(output_dir, "tokenizer_metadata.json")
    surface_path = os.path.join(output_dir, "train_surface.txt")
    diacs_path = os.path.join(output_dir, "train_diacs.txt")

    print("=" * 78)
    print("   TRAINING FDA BPE TOKENIZER DYNAMICALLY FROM DUAL STREAMS (TASHKEELA)")
    print("=" * 78)

    # 1. Create dual streams (surface stream & diacritic stream)
    create_dual_streams(preprocessed_train_path, surface_path, diacs_path, max_lines=max_train_lines)

    # 2. Extract diacritics dynamically from the diacritic stream
    diacritics, presplit_to_unified = discover_unique_diacritics(diacs_path)
    num_diacs = len(diacritics)
    diac_id_min = len(SPECIAL_TOKENS)
    diac_id_max = diac_id_min + num_diacs - 1
    surface_rand_min = len(SPECIAL_TOKENS) + num_diacs

    # 3. Extract characters from the surface stream
    characters = discover_surface_characters(surface_path)

    # Strict order: Special (0..6) + Diacritics (7..7+num_diacs-1) + Characters
    strict_order = SPECIAL_TOKENS + diacritics + characters
    print(f"\n[+] Strict initial vocabulary layout ({len(strict_order)} tokens):")
    print(f"    • Special Tokens  : IDs [0 .. {len(SPECIAL_TOKENS)-1}]")
    print(f"    • Diacritic Stream: IDs [{diac_id_min} .. {diac_id_max}] ({num_diacs} classes)")
    print(f"    • Surface Chars   : IDs [{surface_rand_min} .. {len(strict_order)-1}] ({len(characters)} chars)")

    # 4. Train BPE on surface stream
    print(f"\n[+] Training BPE merges on {surface_path} (target vocab: {vocab_size})...")
    t0 = time.time()
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=diacritics + characters,
        min_frequency=2,
    )
    tokenizer.train([surface_path], trainer)
    print(f"[+] BPE training completed in {time.time()-t0:.1f}s.")

    # 5. Enforce strict ordering
    print("[+] Remapping vocabulary to enforce exact FDA token ordering...")
    tokenizer_data = json.loads(tokenizer.to_str())
    old_vocab = tokenizer_data["model"]["vocab"]

    remaining_tokens = [
        tok for tok, _ in sorted(old_vocab.items(), key=lambda x: x[1])
        if tok not in strict_order
    ]

    num_merges_to_keep = vocab_size - len(strict_order)
    if num_merges_to_keep > 0:
        remaining_tokens = remaining_tokens[:num_merges_to_keep]
    else:
        remaining_tokens = []

    new_vocab = {}
    current_id = 0
    for tok in strict_order:
        new_vocab[tok] = current_id
        current_id += 1
    for tok in remaining_tokens:
        new_vocab[tok] = current_id
        current_id += 1

    tokenizer_data["model"]["vocab"] = new_vocab

    # Filter merges to keep only valid pairs in new_vocab
    new_merges = []
    for merge in tokenizer_data["model"]["merges"]:
        p1, p2 = merge[0], merge[1]
        merged = p1 + p2
        if p1 in new_vocab and p2 in new_vocab and merged in new_vocab:
            new_merges.append(merge)
    tokenizer_data["model"]["merges"] = new_merges

    # Save tokenizer JSON
    unified_tokenizer = Tokenizer.from_str(json.dumps(tokenizer_data, ensure_ascii=False))
    unified_tokenizer.save(out_tok_path)
    print(f"[+] Saved newly trained tokenizer to: {out_tok_path} (Vocab: {unified_tokenizer.get_vocab_size()})")

    # Clean up temp stream files
    for p in (surface_path, diacs_path):
        if os.path.exists(p):
            os.remove(p)

    # 6. Generate dynamic metadata
    diac_id_to_str = {}
    for idx, sym in enumerate(diacritics):
        uid = diac_id_min + idx
        diac_id_to_str[str(uid)] = sym if sym != DIAC_NONE else "none"

    case_diac_ids = [
        diac_id_min + idx
        for idx, sym in enumerate(diacritics)
        if any(c in CASE_ENDING_SYMBOLS for c in sym)
    ]

    metadata = {
        "vocab_size": unified_tokenizer.get_vocab_size(),
        "special_tokens": SPECIAL_TOKENS,
        "diac_id_min": diac_id_min,
        "diac_id_max": diac_id_max,
        "diac_classes": num_diacs,
        "none_diac_id": diac_id_min,
        "surface_rand_min": surface_rand_min,
        "diac_symbols": diacritics,
        "diac_id_to_str": diac_id_to_str,
        "case_diac_ids": case_diac_ids,
        "presplit_to_unified": {str(k): v for k, v in presplit_to_unified.items()},
        "num_surface_chars": len(characters),
        "num_bpe_merges": len(remaining_tokens),
    }

    with open(out_meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[+] Saved dynamic metadata to: {out_meta_path} (diac_classes={num_diacs})")
    print("=" * 78)
    return metadata


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train FDA BPE Tokenizer from Dual Streams")
    parser.add_argument("--train_prep", type=str, default="data_preprocessed/train_prep.txt")
    parser.add_argument("--output_dir", type=str, default="tokenizer")
    parser.add_argument("--vocab_size", type=int, default=32_000)
    parser.add_argument("--max_lines", type=int, default=None)
    args = parser.parse_args()

    train_fda_tokenizer(
        preprocessed_train_path=args.train_prep,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        max_train_lines=args.max_lines,
    )
