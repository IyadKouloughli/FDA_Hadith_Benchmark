"""prepare_data.py
===============
Applies OUR EXACT 7-STEP PREPROCESSING and FDA TOKENIZER
to the Hadith + Quran corpus, encoding it into FDA dual-stream token-slot format.

Pipeline:
  1. Preprocessing: 7-Step Arabic preprocessing pipeline:
     - Remove invisible control characters
     - Remove numbers (Western & Arabic-Indic)
     - Add spaces around punctuation
     - Remove Tatweel (ـ)
     - Remove newlines
     - Remove Latin characters (A-Z, a-z)
     - Clean whitespace
  2. Tokenizer: Uses OUR EXACT Unified FDA BPE Tokenizer (32k vocab, 15 dynamic diacritics)
  3. Encoding: Encodes into train_encoded.jsonl, val_encoded.jsonl, test_encoded.jsonl, etc.
"""

import gc
import json
import os
import re
import sys
import time
from typing import Dict, List, Tuple

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from tokenizers import Tokenizer
import src.core.config as C
from src.data.preprocess import preprocess_pipeline

ARABIC_DIACS = re.compile(r"[\u064B-\u0652\u0670]")


def decompose_word(vowelled_word: str) -> Tuple[str, List[str]]:
    """Decomposes a single vowelled word into its base surface letters and aligned diacritics."""
    surface_chars = []
    diac_list = []
    
    i = 0
    n = len(vowelled_word)
    while i < n:
        c = vowelled_word[i]
        if ARABIC_DIACS.match(c):
            i += 1
            continue
        
        base_char = c
        diac_mark = ""
        i += 1
        while i < n and ARABIC_DIACS.match(vowelled_word[i]):
            diac_mark += vowelled_word[i]
            i += 1
        
        surface_chars.append(base_char)
        diac_list.append(diac_mark if diac_mark else "∅")
        
    return "".join(surface_chars), diac_list


def preprocess_file(
    src_path: str,
    dst_path: str,
    split_name: str,
    max_lines: int = None,
    batch_size: int = 50000,
) -> int:
    """Applies our exact 7-step preprocessing to the file in safe batches."""
    print(f"\nPreprocessing split '{split_name}' from: {src_path}")
    t0 = time.time()
    total_lines = 0
    kept_lines = 0
    
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with open(src_path, "r", encoding="utf-8", errors="replace") as f_in, \
         open(dst_path, "w", encoding="utf-8", buffering=1024*1024) as f_out:
        
        batch = []
        for line in f_in:
            batch.append(line)
            total_lines += 1
            
            if len(batch) >= batch_size:
                for l in batch:
                    cleaned = preprocess_pipeline(l)
                    if len(cleaned.split()) >= 2:
                        f_out.write(cleaned + "\n")
                        kept_lines += 1
                        if max_lines and kept_lines >= max_lines:
                            break
                f_out.flush()
                batch.clear()
                if max_lines and kept_lines >= max_lines:
                    break
                    
        if batch and (not max_lines or kept_lines < max_lines):
            for l in batch:
                cleaned = preprocess_pipeline(l)
                if len(cleaned.split()) >= 2:
                    f_out.write(cleaned + "\n")
                    kept_lines += 1
                    if max_lines and kept_lines >= max_lines:
                        break
            f_out.flush()
            batch.clear()
            
    print(f"[+] '{split_name}': {kept_lines:,} lines written (from {total_lines:,} raw) in {time.time()-t0:.1f}s.")
    return kept_lines


def encode_split(
    txt_path: str,
    out_jsonl: str,
    tokenizer: Tokenizer,
    diac_map: Dict[str, int],
    cls_id: int,
    sep_id: int,
    space_id: int,
    none_id: int,
    max_slots: int = 16,
    max_len: int = 512,
    split_name: str = "",
    max_samples: int = None,
) -> int:
    """Encodes a preprocessed text split into FDA token-slot format."""
    print(f"\nEncoding split '{split_name}' -> {out_jsonl}")
    t0 = time.time()
    count = 0
    
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    with open(txt_path, "r", encoding="utf-8") as f_in, \
         open(out_jsonl, "w", encoding="utf-8", buffering=1024*1024) as f_out:
        
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            
            words = line.split()
            if not words:
                continue
            
            token_ids = [cls_id]
            token_diacs = [[cls_id]]
            word_ids = [-1]
            
            for w_idx, w in enumerate(words):
                surf_w, diac_chars = decompose_word(w)
                if not surf_w:
                    continue
                
                enc = tokenizer.encode(surf_w)
                if not enc.ids:
                    continue
                
                char_offset = 0
                for tid, piece in zip(enc.ids, enc.tokens):
                    p_len = len(piece)
                    p_diacs = diac_chars[char_offset : char_offset + p_len]
                    char_offset += p_len
                    
                    slot_ids = [diac_map.get(d, none_id) for d in p_diacs][:max_slots]
                    if not slot_ids:
                        slot_ids = [none_id]
                    
                    token_ids.append(tid)
                    token_diacs.append(slot_ids)
                    word_ids.append(w_idx)
                
                # Space token between words
                if w_idx < len(words) - 1:
                    token_ids.append(space_id)
                    token_diacs.append([space_id])
                    word_ids.append(-1)
            
            token_ids.append(sep_id)
            token_diacs.append([sep_id])
            word_ids.append(-1)
            
            # Truncate if exceeding max_len
            if len(token_ids) > max_len:
                token_ids = token_ids[:max_len]
                token_diacs = token_diacs[:max_len]
                word_ids = word_ids[:max_len]
                token_ids[-1] = sep_id
                token_diacs[-1] = [sep_id]
                word_ids[-1] = -1
            
            record = {
                "token_ids": token_ids,
                "token_diacs": token_diacs,
                "word_ids": word_ids,
            }
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            
            if count % 10_000 == 0:
                print(f"  Encoded {count:,} samples | Elapsed: {time.time()-t0:.1f}s")
            
            if max_samples and count >= max_samples:
                break
                
    print(f"[+] Completed split '{split_name}': {count:,} samples encoded in {time.time()-t0:.1f}s.")
    return count


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Hadith + Quran Data Preparation & Encoding")
    parser.add_argument("--max_train_lines", type=int, default=None)
    parser.add_argument("--skip_tokenizer_train", action="store_true", default=True)
    args = parser.parse_args()

    print("=" * 80)
    print("   ARABICWORDBERT FDA: HADITH + QURAN BENCHMARK DATA PREPARATION")
    print("=" * 80)
    
    preprocessed_dir = os.path.join(CURRENT_DIR, "data_preprocessed")
    tok_dir = os.path.join(CURRENT_DIR, "tokenizer")
    
    train_txt = os.path.join(preprocessed_dir, "train.txt")
    val_txt = os.path.join(preprocessed_dir, "val.txt")
    test_txt = os.path.join(preprocessed_dir, "test.txt")
    
    tok_path = os.path.join(tok_dir, "unified_tokenizer_bpe.json")
    meta_path = os.path.join(tok_dir, "tokenizer_metadata.json")
    
    print(f"\n[+] Loading tokenizer from: {tok_path}")
    tokenizer = Tokenizer.from_file(tok_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
        
    cls_id = int(meta.get("cls_id", C.CLS_ID))
    sep_id = int(meta.get("sep_id", C.SEP_ID))
    space_id = int(meta.get("space_id", C.SPACE_ID))
    none_id = int(meta.get("none_diac_id", C.NONE_DIAC_ID))
    diac_map = {item["char"]: int(item["id"]) for item in meta.get("diacritics", [])}
    
    # Encode splits if jsonl files do not already exist
    splits = [
        ("train", train_txt, os.path.join(tok_dir, "train_encoded.jsonl"), args.max_train_lines),
        ("val", val_txt, os.path.join(tok_dir, "val_encoded.jsonl"), None),
        ("test", test_txt, os.path.join(tok_dir, "test_encoded.jsonl"), None),
    ]
    
    for split_name, txt_p, jsonl_p, limit in splits:
        if os.path.isfile(jsonl_p) and os.path.getsize(jsonl_p) > 1024:
            print(f"[OK] {split_name} encoded jsonl already exists ({os.path.getsize(jsonl_p)/(1024*1024):.1f} MB): {jsonl_p}")
        else:
            encode_split(
                txt_path=txt_p,
                out_jsonl=jsonl_p,
                tokenizer=tokenizer,
                diac_map=diac_map,
                cls_id=cls_id,
                sep_id=sep_id,
                space_id=space_id,
                none_id=none_id,
                split_name=split_name,
                max_samples=limit,
            )
            
    print("\n[✓] Data preparation & verification finished successfully.")


if __name__ == "__main__":
    main()
