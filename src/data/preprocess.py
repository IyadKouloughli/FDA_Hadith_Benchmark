"""Hadith Text Preprocessing and Splitting.

Reads Arabic_Text from hadith_data/train.json and produces cleaned,
split text files under preprocessed/ (train.txt, val.txt, test.txt).

Preprocessing pipeline (in order):
  1. Strip invisible Unicode control characters (U+200F, U+200E, …)
  2. Remove all numbers (Western 0-9 and Arabic-Indic ٠-٩)
  3. Add space between punctuation and words (keeps original Arabic punctuation)
  4. Remove Tatweel (ـ)
  5. Remove internal newlines
  6. Remove Latin characters (A-Z, a-z) — keep Arabic only
  7. Whitespace cleanup
  8. Split into Train (80%), Val (10%), Test (10%) with fixed seed 42
"""

import json
import os
import random
import re
from typing import Dict, List, Optional

from src.core import config as C

# Regex patterns
_INVISIBLE_RE = re.compile(r"[\u200f\u200e\u200b\u200c\u200d\ufeff]")
_NUMBERS_RE = re.compile(r"[0-9\u0660-\u0669]")
_PUNCT_SPACING_RE = re.compile(r"([.,;:!?\'\"()\[\]{}«»؟؛،])")
_TAWEEL_RE = re.compile(r"\u0640")
_LATIN_RE = re.compile(r"[A-Za-z]")


def remove_invisible(text: str) -> str:
    """Strip invisible Unicode control characters from text."""
    return _INVISIBLE_RE.sub("", text)


def remove_numbers(text: str) -> str:
    """Remove all numbers (Western and Arabic-Indic)."""
    return _NUMBERS_RE.sub("", text)


def add_space_punctuation(text: str) -> str:
    """Add spaces around punctuation marks."""
    return _PUNCT_SPACING_RE.sub(r" \1 ", text)


def remove_taweel(text: str) -> str:
    """Remove Arabic Tatweel (ـ) from text."""
    return _TAWEEL_RE.sub("", text)


def remove_newlines(text: str) -> str:
    """Remove internal newlines and carriage returns, replacing with spaces."""
    return text.replace("\n", " ").replace("\r", " ")


def remove_latin(text: str) -> str:
    """Remove all Latin characters (A-Z, a-z) — keep Arabic only."""
    return _LATIN_RE.sub("", text)


def clean_whitespace(text: str) -> str:
    """Collapse multiple spaces and strip leading/trailing whitespace."""
    return re.sub(r" +", " ", text).strip()


def preprocess_pipeline(text: str) -> str:
    """Apply all 7 preprocessing steps in exact order."""
    text = remove_invisible(text)
    text = remove_numbers(text)
    text = add_space_punctuation(text)
    text = remove_taweel(text)
    text = remove_newlines(text)
    text = remove_latin(text)
    return clean_whitespace(text)


def preprocess_hadith_corpus(
    input_json: Optional[str] = None,
    output_dir: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, int]:
    """Load train.json, preprocess lines, and split into train/val/test."""
    json_path = input_json or os.path.join(C.BASE_DIR, "hadith_data", "train.json")
    out_dir = output_dir or C.PREPROCESSED_DIR

    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"Hadith dataset not found at: {json_path}")

    print("=" * 65)
    print("  Arabic Hadith Preprocessing & Splitting (with Latin Removal)")
    print("=" * 65)
    print(f"Loading: {json_path} ...")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data):,} raw records.")

    print("Applying 7-step pipeline (including remove_latin) ...")
    processed: List[str] = []
    empty_count = 0

    for row in data:
        raw_text = row.get("Arabic_Text", "") or ""
        if not raw_text.strip():
            empty_count += 1
            continue
        cleaned = preprocess_pipeline(raw_text)
        if cleaned:
            processed.append(cleaned)
        else:
            empty_count += 1

    print(f"Processed: {len(processed):,} valid sentences (empty/dropped: {empty_count:,}).")

    # Reproducible shuffle
    rng = random.Random(seed)
    rng.shuffle(processed)

    total = len(processed)
    train_end = int(total * 0.80)
    val_end = train_end + int(total * 0.10)

    train_data = processed[:train_end]
    val_data = processed[train_end:val_end]
    test_data = processed[val_end:]

    os.makedirs(out_dir, exist_ok=True)
    train_file = os.path.join(out_dir, "train.txt")
    val_file = os.path.join(out_dir, "val.txt")
    test_file = os.path.join(out_dir, "test.txt")

    with open(train_file, "w", encoding="utf-8") as f:
        f.write("\n".join(train_data) + "\n")
    with open(val_file, "w", encoding="utf-8") as f:
        f.write("\n".join(val_data) + "\n")
    with open(test_file, "w", encoding="utf-8") as f:
        f.write("\n".join(test_data) + "\n")

    print(f"Saved Train : {len(train_data):,} lines -> {train_file}")
    print(f"Saved Val   : {len(val_data):,} lines -> {val_file}")
    print(f"Saved Test  : {len(test_data):,} lines -> {test_file}")
    print("=" * 65)

    return {
        "train": len(train_data),
        "val": len(val_data),
        "test": len(test_data),
    }


def main():
    preprocess_hadith_corpus()


if __name__ == "__main__":
    main()
