"""Dynamic configuration for ArabicWordBERT FDA-MLM on Pure Hadith Benchmark.

Single source of truth. Configured to match the exact setup of FDA_Tashkeela_Benchmark and FDA_Hadith_Quran_Benchmark
(30,000 steps across 3 phases, seed 42, 6 layers, 512 dim, 8 heads, Position-Aware Concat Proj).
"""

import json
import os
from typing import Dict, List, Optional, Set

from src.core.constants import (
    CASE_ENDING_SYMBOLS,
    CLS_ID,
    MASK_DIAC_ID,
    MASK_SURFACE_ID,
    PAD_ID,
    SEP_ID,
    SPACE_ID,
    UNK_ID,
)

# Base Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_PREPROCESSED_DIR = os.path.join(BASE_DIR, "data_preprocessed")
TOKENIZER_DIR = os.path.join(BASE_DIR, "tokenizer")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
EVAL_DATASETS_DIR = os.path.join(BASE_DIR, "eval_datasets")
OUTPUTS_DIR = os.path.join(BASE_DIR, "evaluation_outputs")

UNIFIED_TOKENIZER_PATH = os.path.join(TOKENIZER_DIR, "unified_tokenizer_bpe.json")
TOKENIZER_METADATA_PATH = os.path.join(TOKENIZER_DIR, "tokenizer_metadata.json")

TRAIN_JSONL = os.path.join(TOKENIZER_DIR, "train_encoded.jsonl")
VAL_JSONL = os.path.join(TOKENIZER_DIR, "val_encoded.jsonl")
TEST_JSONL = os.path.join(TOKENIZER_DIR, "test_encoded.jsonl")
HADITH_TEST_JSONL = os.path.join(TOKENIZER_DIR, "hadith_test_encoded.jsonl")
QURAN_TEST_JSONL = os.path.join(TOKENIZER_DIR, "quran_test_encoded.jsonl")

CKPT_BEST = os.path.join(CHECKPOINT_DIR, "best_model.pt")
CKPT_LATEST = os.path.join(CHECKPOINT_DIR, "latest_checkpoint.pt")
CKPT_PHASE1_BEST = os.path.join(CHECKPOINT_DIR, "checkpoint_phase1_best.pt")
CKPT_PHASE2_BEST = os.path.join(CHECKPOINT_DIR, "checkpoint_phase2_best.pt")
CKPT_PHASE3_BEST = os.path.join(CHECKPOINT_DIR, "checkpoint_phase3_best.pt")
CKPT_STAGE1_BEST = CKPT_PHASE1_BEST
CKPT_STAGE2_BEST = CKPT_PHASE2_BEST
CKPT_STAGE3_BEST = CKPT_PHASE3_BEST

# Model Dimensions (Matching our exact ArabicWordBERT architecture: 6 layers, 8 heads, 512 dim, 2048 FF)
D_MODEL = 512
D_FF = 2048
N_LAYERS = 6
N_HEADS = 8
MAX_LENGTH = 512
DROPOUT = 0.1

# Multi-slot Diacritic Configuration
MAX_DIACS_PER_TOKEN = 16

# Dynamic Vocabulary & Diacritic Defaults
VOCAB_SIZE: int = 32_000
DIAC_ID_MIN: int = 7
DIAC_ID_MAX: int = 22
DIAC_CLASSES: int = 16
NONE_DIAC_ID: int = 7
SURFACE_RAND_MIN: int = 23

DIAC_SYMBOLS: List[str] = []
DIAC_ID_TO_STR: Dict[int, str] = {}
DIAC_STR_TO_ID: Dict[str, int] = {}
CASE_DIAC_IDS: Set[int] = set()

# Training Hyperparameters
BATCH_SIZE = 32
GRAD_ACCUM = 4
LR = 1e-4
WARMUP = 1000
TOTAL_STEPS = 35000
SEED = 42
FP16 = True
GRAD_CKPT = True
NUM_WORKERS = 2 if os.name != "nt" else 0

# Masking Probabilities
P1_MLM_RATE = 0.15   # 15% standard BERT rate
P2_WWM_RATE = 0.15   # whole-word masking rate
MASK_PROB = 0.80
KEEP_PROB = 0.10
RAND_PROB = 0.10

# 3-Stage Curriculum Schedule (Total Steps: 35,000)
# Phase 1 & 2 maintain exact baseline duration (21,000 total steps)
# All 5,000 additional steps are dedicated exclusively to Phase 3 (Full Diacritizer)
PHASE1_STEP_END = 9000       # Steps 0 to 9,000: Token MLM (Exact 9,000 steps)
BLEND_1_2_STEP_END = 10500   # Steps 9,000 to 10,500: Linear Blend 1->2 (Exact 1,500 steps)
PHASE2_STEP_END = 19500      # Steps 10,500 to 19,500: Whole-Word Masking (Exact 9,000 steps)
BLEND_2_3_STEP_END = 21000   # Steps 19,500 to 21,000: Annealing Blend 2->3 (Exact 1,500 steps)
# Phase 3: Steps 21,000 to 35,000 (14,000 steps, +55% increase over baseline 9,000 steps)

PHASE1_END = 9000 / 35000       # ~0.25714
BLEND_1_2_END = 10500 / 35000   # 0.30
PHASE2_END = 19500 / 35000      # ~0.55714
BLEND_2_3_END = 21000 / 35000   # 0.60
PHASE3_START = 21000 / 35000    # 0.60

# Validation & Regularization
EVAL_EVERY = 500
PATIENCE = 8
P2_PATIENCE = 10
LABEL_SMOOTHING = 0.1
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0


def sync_with_tokenizer(metadata_path: Optional[str] = None) -> bool:
    """Dynamically reads tokenizer_metadata.json to configure exact IDs and heads."""
    global VOCAB_SIZE, DIAC_ID_MIN, DIAC_ID_MAX, DIAC_CLASSES
    global NONE_DIAC_ID, SURFACE_RAND_MIN
    global DIAC_SYMBOLS, DIAC_ID_TO_STR, DIAC_STR_TO_ID, CASE_DIAC_IDS

    meta_file = metadata_path or TOKENIZER_METADATA_PATH
    if not os.path.isfile(meta_file):
        return False

    try:
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)

        VOCAB_SIZE = int(meta.get("vocab_size", VOCAB_SIZE))
        DIAC_ID_MIN = int(meta.get("diac_id_min", DIAC_ID_MIN))
        DIAC_ID_MAX = int(meta.get("diac_id_max", DIAC_ID_MAX))
        DIAC_CLASSES = int(meta.get("diac_classes", DIAC_CLASSES))
        NONE_DIAC_ID = int(meta.get("none_diac_id", DIAC_ID_MIN))
        SURFACE_RAND_MIN = int(meta.get("surface_rand_min", DIAC_ID_MAX + 1))

        symbols = meta.get("diac_symbols", [])
        if symbols:
            DIAC_SYMBOLS = symbols
            DIAC_ID_TO_STR = {DIAC_ID_MIN + i: s for i, s in enumerate(symbols)}
            DIAC_STR_TO_ID = {s: DIAC_ID_MIN + i for i, s in enumerate(symbols)}
            CASE_DIAC_IDS = {
                DIAC_ID_MIN + i
                for i, s in enumerate(symbols)
                if s in CASE_ENDING_SYMBOLS
            }

        return True
    except Exception as e:
        print(f"[!] Warning: Failed to sync config from {meta_file}: {e}")
        return False


# Auto-sync on module import if metadata is present
sync_with_tokenizer()
