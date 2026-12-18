"""Dynamic, data-driven tokenizer builder for ArabicWordBERT FDA-MLM on Tashkeela.

Constructs the unified 32k vocabulary directly from Tashkeela training data:
  1. Special tokens (IDs 0..6: [PAD], [UNK], [CLS], [SEP], [MASK], [SPACE], [MASK_DIAC])
  2. Unique diacritics discovered in Tashkeela diacritic stream (IDs 7 .. 7 + N_diac - 1)
  3. Unique surface characters discovered in Tashkeela surface text
  4. Top-K BPE merges trained on Tashkeela surface text to reach exactly VOCAB_SIZE (32,000).

Exports:
  - tokenizer/unified_tokenizer_bpe.json
  - tokenizer/tokenizer_metadata.json
"""

import json
import os
import re
import sys
import glob
from collections import Counter
from typing import Dict, List, Set, Tuple

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

from src.core.constants import (
    CASE_ENDING_SYMBOLS,
    COMBO_NAMES,
    DIAC_NONE,
    KNOWN_COMBO_SYMBOLS,
    SPECIAL_TOKENS,
)
from src.core import config as C

ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670]")


def extract_surface_and_diacs(vowelled_text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Separates vowelled Arabic text into:
      - undiacritized surface text
      - list of (char, diac_symbol) pairs
    """
    surface_chars = []
    char_diac_pairs = []
    
    i = 0
    n = len(vowelled_text)
    while i < n:
        c = vowelled_text[i]
        if ARABIC_DIACRITICS.match(c):
            # Diacritic without base letter, skip
            i += 1
            continue
        
        # Base letter or space/punct
        base_char = c
        diac_mark = ""
        i += 1
        
        # Consume any following diacritic marks (e.g. shadda + fatha)
        while i < n and ARABIC_DIACRITICS.match(vowelled_text[i]):
            diac_mark += vowelled_text[i]
            i += 1
        
        surface_chars.append(base_char)
        if base_char not in " \t\n\r":
            char_diac_pairs.append((base_char, diac_mark if diac_mark else DIAC_NONE))

    return "".join(surface_chars), char_diac_pairs


def build_tashkeela_tokenizer(
    data_dir: str,
    output_dir: str,
    vocab_size: int = 32_000,
    max_sentences: int = 500_000,
):
    """Builds unified BPE tokenizer and metadata from Tashkeela train files."""
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 80)
    print("   Building 32k FDA Unified Tokenizer on Tashkeela")
    print("=" * 80)
    print(f"Data Dir   : {data_dir}")
    print(f"Output Dir : {output_dir}")
    print(f"Vocab Size : {vocab_size}")

    # Gather train files
    train_files = glob.glob(os.path.join(data_dir, "train", "*.txt"))
    if not train_files:
        train_files = glob.glob(os.path.join(data_dir, "*.txt"))
    
    if not train_files:
        raise FileNotFoundError(f"No .txt training files found in {data_dir}")
    
    print(f"Found {len(train_files)} training files.")

    # Step 1: Scan corpus to extract surface text and discover all unique diacritics
    print("\nScanning corpus for diacritics and building surface corpus...")
    surface_temp_path = os.path.join(output_dir, "train_surface_corpus.txt")
    diac_counter: Counter[str] = Counter()
    char_counter: Counter[str] = Counter()
    
    sentence_count = 0
    with open(surface_temp_path, "w", encoding="utf-8") as out_surf:
        for fpath in train_files:
            with open(fpath, "r", encoding="utf-8", errors="replace") as f_in:
                for line in f_in:
                    line = line.strip()
                    if not line:
                        continue
                    
                    surf_line, pairs = extract_surface_and_diacs(line)
                    out_surf.write(surf_line + "\n")
                    
                    for ch, d in pairs:
                        char_counter[ch] += 1
                        diac_counter[d] += 1
                    
                    sentence_count += 1
                    if sentence_count % 100_000 == 0:
                        print(f"  Processed {sentence_count:,} sentences...")
                    
                    if max_sentences and sentence_count >= max_sentences:
                        break
            if max_sentences and sentence_count >= max_sentences:
                break

    print(f"Scanned {sentence_count:,} sentences total.")
    print(f"Unique diacritic combinations found: {len(diac_counter)}")

    # Step 2: Establish the dynamic diacritic symbols
    # Guarantee DIAC_NONE ('∅') is at index 0
    discovered_diacs = [d for d in KNOWN_COMBO_SYMBOLS if d in diac_counter and d != DIAC_NONE]
    # Add any extra discovered combos
    for d, _ in diac_counter.most_common():
        if d != DIAC_NONE and d not in discovered_diacs:
            discovered_diacs.append(d)

    diac_symbols = [DIAC_NONE] + discovered_diacs
    diac_id_min = len(SPECIAL_TOKENS)  # 7
    diac_id_max = diac_id_min + len(diac_symbols) - 1
    diac_classes = len(diac_symbols)

    print(f"\nDiacritic Stream Range: IDs {diac_id_min} .. {diac_id_max} ({diac_classes} classes)")
    for idx, sym in enumerate(diac_symbols):
        name = COMBO_NAMES.get(sym, repr(sym))
        cnt = diac_counter.get(sym, 0)
        print(f"  [{diac_id_min + idx:2d}] '{sym}' ({name:<20}): {cnt:,} occurrences")

    # Step 3: Train BPE Tokenizer on surface text
    print("\nTraining BPE on surface corpus...")
    initial_alphabet = sorted([ch for ch, _ in char_counter.most_common() if ch not in " \t\n\r"])
    all_initial_tokens = SPECIAL_TOKENS + diac_symbols + initial_alphabet

    tok = Tokenizer(BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=all_initial_tokens,
        initial_alphabet=initial_alphabet,
        min_frequency=2,
        show_progress=True,
    )

    tok.train([surface_temp_path], trainer)

    # Save tokenizer JSON
    tok_path = os.path.join(output_dir, "unified_tokenizer_bpe.json")
    tok.save(tok_path)
    print(f"[+] Saved unified tokenizer to: {tok_path}")

    # Remove temporary surface corpus file
    if os.path.exists(surface_temp_path):
        os.remove(surface_temp_path)

    # Step 4: Save dynamic metadata
    vocab = tok.get_vocab()
    actual_vocab_size = len(vocab)
    none_diac_id = diac_id_min

    meta = {
        "vocab_size": actual_vocab_size,
        "special_tokens": SPECIAL_TOKENS,
        "diac_id_min": diac_id_min,
        "diac_id_max": diac_id_max,
        "diac_classes": diac_classes,
        "none_diac_id": none_diac_id,
        "surface_rand_min": diac_id_max + 1,
        "diac_symbols": diac_symbols,
        "case_ending_symbols": list(CASE_ENDING_SYMBOLS),
        "total_scanned_sentences": sentence_count,
    }

    meta_path = os.path.join(output_dir, "tokenizer_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[+] Saved dynamic metadata to: {meta_path}")

    print("\nTokenizer Build Summary:")
    print(f"  - Vocab Size    : {actual_vocab_size}")
    print(f"  - Diac Classes  : {diac_classes} (IDs {diac_id_min}..{diac_id_max})")
    print(f"  - None Diac ID  : {none_diac_id} ('{DIAC_NONE}')")
    print("=" * 80)


if __name__ == "__main__":
    raw_dataset = os.path.join(C.BASE_DIR, "data_raw", "dataset")
    out_tokenizer = os.path.join(C.BASE_DIR, "tokenizer")
    build_tashkeela_tokenizer(raw_dataset, out_tokenizer, vocab_size=32_000)
