# ArabicWordBERT FDA-MLM (`FDA_Hadith_Benchmark`): Complete Technical & Reproduction Specification

> **Purpose of This Document:** This specification provides an exact, self-contained, code-verified blueprint of the **`FDA_Hadith_Benchmark`** project (ArabicWordBERT with **Fused Diacritic-Aware Masked Language Modeling [FDA-MLM]**, **Position-Aware Concat-Projection Fusion**, and a **6-layer DeBERTa Disentangled Self-Attention Encoder** trained on the Pure Hadith corpus). Another AI or engineer reading **only this document** can understand the full design and reproduce the tokenizer, dual-stream data encoding, embedding fusion, DeBERTa architecture, 3-phase curriculum training, loss computation, and diacritization inference **100% faithfully** with zero ambiguity.

---

## 1. Executive Summary & Core Paradigm

| Component | Exact Specification |
| :--- | :--- |
| **Model Name** | **ArabicWordBERT FDA-MLM** (`ArabicWordBERTForPretraining`) |
| **Domain / Corpus** | Pure Classical Hadith (`data_preprocessed/train.txt`: 26,990 lines / 2,120,961 words) |
| **Tokenizer Type** | **FDA (Fused Diacritic-Aware) Dual-Stream BPE** (`vocab_size = 32,000`, `31,918` merges, `15` dynamic diacritic classes) |
| **Encoder Architecture** | 6-Layer Pre-LN **DeBERTa** with Disentangled Relative Self-Attention (`d_model=512`, `n_heads=8`, `d_ff=2048`, `max_length=512`) |
| **Embedding Mechanism** | Shared Surface+Diacritic Lookup (`32,000 x 512`) + Within-Token Character Position MLP (`max_chars=16`) + Zero-Leakage Masked Sum + **Concat-Projection Fusion** (`1024 -> 512`) |
| **Prediction Heads** | 1) Surface Subword MLM Head (`[B, L, 32000]`) <br> 2) Multi-Slot Diacritic Head (`[B, L, 16, 15]`, character-slot level) |
| **Total Parameters** | **57,250,063** (~57.25M), all trainable, weights untied |
| **Curriculum Budget** | **35,000 optimizer steps** (`batch_size=32`, `grad_accum=4`, effective batch `128`, seed `42`, FP16 AMP) |
| **Training Phases** | Phase 1 (Token MLM: 0–9k) → Blend 1→2 (9k–10.5k) → Phase 2 (WWM: 10.5k–19.5k) → Blend 2→3 (19.5k–21k) → Phase 3 (Full Sequence Diacritization: 21k–35k) |
| **Loss Function** | Label-smoothed Cross-Entropy (`label_smoothing=0.1`, `ignore_index=-1`): <br> Phases 1 & 2: $\frac{1}{2}(\mathcal{L}_{\text{surface}} + \mathcal{L}_{\text{diac}})$ <br> Phase 3: $\mathcal{L}_{\text{diac}}$ only |

### Repository Map (Active vs. Legacy/Reference Files)

- **Active Core & Configuration:**
  - `src/core/constants.py` — Special token IDs, Unicode diacritics, canonical combo symbols, case-ending sets.
  - `src/core/config.py` — Master hyperparameters (`D_MODEL=512`, `TOTAL_STEPS=35000`, curriculum boundaries) and `sync_with_tokenizer()`.
- **Active Data & Tokenizer:**
  - `src/data/preprocess.py` — 7-step Arabic text cleaning pipeline and 80/10/10 splitting.
  - `train_tokenizer.py` — Dual-stream factorization (`presplit_word`, `create_dual_streams`) and dynamic FDA BPE tokenizer builder.
  - `tokenizer/unified_tokenizer_bpe.json` & `tokenizer/tokenizer_metadata.json` — Trained 32k tokenizer and metadata.
  - `tokenizer/{train,val,test}_encoded.jsonl` — Pre-encoded dual-stream datasets.
  - `src/data/dataset.py` — `ArabicWordDataset`, `ArabicCollator`, curriculum scheduler (`get_curriculum_stage`, `get_phase`), masking (`_mask_phase1`, `_mask_phase2`, `_mask_phase3`), and batch accuracy metrics.
- **Active Model:**
  - `src/models/embeddings.py` — `SharedEmbedding`, `WordBERTEmbedding`, `ConcatProjectionFusion`, `RelativePositionEmbedding`.
  - `src/models/layers.py` — `DisentangledSelfAttention`, `DebertaLayer`.
  - `src/models/heads.py` — `MLMHead`, `MultiDiacHead` (`DiacHead`).
  - `src/models/wordbert.py` — `ArabicWordBERT`, `ArabicWordBERTForPretraining`.
- **Active Pipelines & Verification:**
  - `train.py` / `src/pipelines/train.py` — Training loop, AdamW, cosine LR, FP16 AMP, logging, checkpointing.
  - `diacritize.py` / `src/pipelines/diacritize.py` — End-to-end unvocalized-to-vocalized inference.
  - `evaluate.py` / `src/pipelines/evaluate.py` — Token/slot evaluation with gold inputs (`ArabicCollator(phase_fn=None)`).
  - `evaluate_full_datasets.py` — End-to-end unvocalized CATT Levenshtein DER/WER/Case-Ending benchmark suite.
  - `dry_run_audit.py` — 8-check smoke test and gradient verification.
- **Important Notes on Legacy/Drifted Files in the Folder:**
  1. `README.md` mentions `30,000 Steps` in its header/control table (from an earlier baseline template), while line 91 of `README.md`, `src/core/config.py`, `dry_run_audit.py`, `ArabicWordBERT_Hadith_Train.ipynb`, `checkpoints/training_summary.json`, and `checkpoints/train_log.csv` confirm the actual project runs **`TOTAL_STEPS = 35,000`**.
  2. `src/tokenizer/build_tokenizer.py` is an unused/legacy Tashkeela builder referencing `data_raw/dataset`; **`train_tokenizer.py`** is the script matching the actual `tokenizer/` files.
  3. `prepare_data.py` contains an older metadata schema lookup (`meta.get("diacritics")`, `meta.get("space_id")`) and non-canonical diacritic concatenation (`decompose_word`) that do **not** match `tokenizer/tokenizer_metadata.json` and `tokenizer/*_encoded.jsonl`. Section 3.5 gives the exact verified encoding algorithm that reproduces all `33,738` JSONL rows with **0 mismatches**.

---

## 2. Corpus Preprocessing & Partitioning (`src/data/preprocess.py`)

### 2.1 The 7-Step Arabic Preprocessing Pipeline

Given raw text (`Arabic_Text` from `hadith_data/train.json`), `preprocess_pipeline(text)` applies these 7 transformations **in strict sequential order**:

1. **Remove invisible Unicode control characters:** Strip `[\u200f\u200e\u200b\u200c\u200d\ufeff]`.
2. **Remove all digits:** Strip Western (`0-9`) and Arabic-Indic (`\u0660-\u0669`) digits via `[0-9\u0660-\u0669]`.
3. **Pad punctuation with spaces:** `re.sub(r"([.,;:!?\'\"()\[\]{}«»؟؛،])", r" \1 ", text)`.
4. **Remove Tatweel (Kashida):** Strip `\u0640` (`ـ`).
5. **Flatten internal newlines:** Replace `\n` and `\r` with `" "`.
6. **Remove Latin characters:** Strip `[A-Za-z]`.
7. **Collapse & strip whitespace:** `re.sub(r" +", " ", text).strip()`.

*Note:* The preprocessing intentionally **preserves** Arabic diacritics, Hamzas/Alif variants (`أ`, `إ`, `آ`, `ا`, `ى`), Teh Marbuta (`ة`), and separated punctuation marks.

### 2.2 Corpus Splits & Verified Statistics

Non-empty preprocessed sentences are shuffled deterministically with `random.Random(42).shuffle(processed)` and split `80% / 10% / 10%`:

| Split | Files (`data_preprocessed/`) | Sentences | Total Words | Min / Max / Avg Words per Sentence | Encoded JSONL (`tokenizer/`) |
| :--- | :--- | ---: | ---: | :---: | :--- |
| **Train** | `train.txt` (`train_prep.txt`) | 26,990 | 2,120,961 | 8 / 1,816 / 78.58 | `train_encoded.jsonl` (26,990 records) |
| **Val** | `val.txt` (`val_prep.txt`) | 3,373 | 262,537 | 13 / 1,642 / 77.83 | `val_encoded.jsonl` (3,373 records) |
| **Test** | `test.txt` (`test_prep.txt`) | 3,375 | 265,174 | 11 / 1,952 / 78.57 | `test_encoded.jsonl` (3,375 records) |
| **Total** | — | **33,738** | **2,648,672** | — | **33,738 records** |

---

## 3. FDA Tokenizer & Vocabulary Construction (`train_tokenizer.py`)

### 3.1 Core Idea: Why FDA (Fused Diacritic-Aware) Tokenization?

Standard subword tokenizers trained directly on diacritized Arabic explode the vocabulary across morphological/vocalization variants of the same stem (e.g., `كَتَبَ`, `كُتِبَ`, `كُتُبٌ` fragment differently). Conversely, stripping diacritics before BPE loses vocalization entirely.

The **FDA Tokenizer** solves this by **factorizing** text into two 1-to-1 aligned streams:
1. **Surface Stream:** Base letters + punctuation only (all diacritics stripped).
2. **Diacritic Stream:** One canonical diacritic class ID per base character.

BPE merges are learned **strictly on the undiacritized surface stream**, guaranteeing that a word always receives the exact same subword segmentation regardless of its diacritics. Meanwhile, both surface tokens and diacritic symbols live inside a **single unified 32,000-entry vocabulary** with fixed deterministic ID ranges.

---

### 3.2 Step 1 — Dual-Stream Factorization & Canonical Diacritic Mapping

Every preprocessed training line is split by whitespace into words. Each word is decomposed character-by-character into `(surface_word, presplit_diac_ids)`.

#### Recognized Arabic Diacritics (`DIACRITICS_SET`)
Nine Unicode diacritic codepoints are recognized:
- `\u064E` (`َ` Fatha)
- `\u064F` (`ُ` Damma)
- `\u0650` (`ِ` Kasra)
- `\u0652` (`ْ` Sukun)
- `\u0651` (`ّ` Shadda)
- `\u064B` (`ً` Tanwin Fath)
- `\u064C` (`ٌ` Tanwin Damm)
- `\u064D` (`ٍ` Tanwin Kasr)
- `\u0670` (`ٰ` Superscript Alef)

#### Canonical `frozenset` Grouping (`_COMBO_TO_ID`)
Whenever one or more diacritic marks follow a base character, they are collected into a Python `frozenset` (which normalizes order—e.g. `َ + ّ` and `ّ + َ` both collapse to `frozenset({SHADDA, FATHA})`—and deduplicates repeated marks) and mapped to a **presplit ID** (`6..21`), defaulting to `6` (`∅` / `none`) for unrecognized combinations:

| Presplit ID | `frozenset` Key | Symbol | Name | Present in Hadith Train? | Unified ID (`presplit_to_unified`) |
| :---: | :--- | :---: | :--- | :---: | :---: |
| `6` | `frozenset()` | `∅` | `none` (unvocalized) | Yes (2,168,576) | **`7`** |
| `7` | `{\u064E}` | `َ` | `fatha` | Yes (2,325,116) | **`8`** |
| `8` | `{\u064F}` | `ُ` | `damma` | Yes (607,926) | **`9`** |
| `9` | `{\u0650}` | `ِ` | `kasra` | Yes (794,448) | **`10`** |
| `10` | `{\u0652}` | `ْ` | `sukun` | Yes (802,274) | **`11`** |
| `11` | `{\u0651}` (or `{\u0651, \u0670}`) | `ّ` | `shadda` | Yes (23) | **`12`** |
| `12` | `{\u064B}` | `ً` | `tanwin_fath` | Yes (29,003) | **`13`** |
| `13` | `{\u064C}` | `ٌ` | `tanwin_damm` | Yes (40,477) | **`14`** |
| `14` | `{\u064D}` | `ٍ` | `tanwin_kasr` | Yes (97,029) | **`15`** |
| `15` | `{\u0670}` | `ٰ` | `superscript_alef` | **No (0)** | *Omitted* |
| `16` | `{\u0651, \u064E}` | `َّ` | `shadda_fatha` | Yes (315,567) | **`16`** |
| `17` | `{\u0651, \u064F}` | `ُّ` | `shadda_damma` | Yes (34,962) | **`17`** |
| `18` | `{\u0651, \u0650}` | `ِّ` | `shadda_kasra` | Yes (43,264) | **`18`** |
| `19` | `{\u0651, \u064B}` | `ًّ` | `shadda_tanwin_fath` | Yes (1,260) | **`19`** |
| `20` | `{\u0651, \u064C}` | `ٌّ` | `shadda_tanwin_damm` | Yes (1,614) | **`20`** |
| `21` | `{\u0651, \u064D}` | `ٍّ` | `shadda_tanwin_kasr` | Yes (4,085) | **`21`** |

- **Output stream files (`data_preprocessed/`):**
  - `train_surface.txt`: space-separated `surface_word`s per line.
  - `train_diacs.txt`: space-separated presplit IDs per word, with words separated by ` | `.
- **Edge-case handling observed in `train_diacs.txt` and `*_encoded.jsonl`:**
  - Leading diacritics appearing *before* the first base character of a word (e.g., typo `'ِباب'`) are ignored rather than attached to the first base character. *(Note: `presplit_word()` in `train_tokenizer.py` omits an `if surface_chars:` guard before `current_diacs.append(c)`, whereas the actual `train_diacs.txt` and `*_encoded.jsonl` artifacts discard leading diacritics.)*
  - Standalone orphan-diacritic whitespace tokens (e.g., `'َ'`, `'ٍ'`) yield an empty `surface_word` and are skipped without incrementing `word_idx`.

---

### 3.3 Step 2 & Step 3 — Dynamic Discovery of Diacritics and Surface Characters

1. **Dynamic Diacritic Class Discovery (`discover_unique_diacritics`):**
   - Scans `train_diacs.txt` and keeps **only** presplit IDs that actually appear at least once.
   - Guarantees `DIAC_NONE` (`"∅"`, presplit ID `6`) occupies the **first diacritic slot** (`Unified ID = 7`).
   - Sorts remaining present presplit IDs in ascending numerical order and assigns Unified IDs `8, 9, ...`.
   - Because presplit ID `15` (`\u0670`) never occurs in the Hadith corpus while standalone Shadda (`11`) occurs 23 times, the Hadith corpus yields **15 diacritic classes (`DIAC_CLASSES = 15`)** occupying **Unified IDs `7..21`**.
   - **Case-Ending Diacritic IDs (`CASE_DIAC_IDS`):** Set of Unified IDs whose symbol contains any of `{FATHA, DAMMA, KASRA, SUKUN, TANWIN_FATH, TANWIN_DAMM, TANWIN_KASR}`:
     `{8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21}` (13 IDs; excludes `7` (`none`) and `12` (standalone `ّ`)).

2. **Surface Character Discovery (`discover_surface_characters`):**
   - Scans `train_surface.txt`, ignoring `SKIP_CHARS = {' ', '\t', '\n', '\r', '|'}`.
   - Sorts all unique characters by `(-frequency, ord(char))` (descending frequency, ascending Unicode code point tie-break).
   - Discovers **60 unique surface characters** (Arabic letters, Hamzas, punctuation, etc.), assigned **Unified IDs `22..81`**.

---

### 3.4 Step 4 & Step 5 — BPE Training & Strict Vocabulary Remapping

1. **BPE Training (`tokenizers` library):**
   - Model: `BPE(unk_token="[UNK]")` (`dropout=None`, `continuing_subword_prefix=None`, `end_of_word_suffix=None`, `fuse_unk=False`, `byte_fallback=False`, `ignore_merges=False`).
   - Pre-tokenizer: `Whitespace()` (`normalizer=None`, `post_processor=None`, `decoder=None`).
   - Trainer: `BpeTrainer(vocab_size=32000, special_tokens=SPECIAL_TOKENS, initial_alphabet=diacritics + characters, min_frequency=2)`.
   - Trained strictly on `data_preprocessed/train_surface.txt`.

2. **Strict Remapping to Enforced FDA ID Layout:**
   The trained BPE `model.vocab` is rebuilt in exact order:
   `strict_order = SPECIAL_TOKENS + diacritics + characters`, followed by the first `32000 - len(strict_order)` BPE merge tokens ordered by original BPE vocab ID. Then `model.merges` is filtered to retain only merges `[p1, p2]` where `p1`, `p2`, and `p1 + p2` all exist in `new_vocab`.

   **Exact Final 32,000-Token Vocabulary Layout (`tokenizer/unified_tokenizer_bpe.json`):**

   | ID Range | Count | Category | Exact Entries / Ordering |
   | :--- | ---: | :--- | :--- |
   | `0 .. 6` | 7 | **Special Tokens** | `0: [PAD]`, `1: [UNK]`, `2: [CLS]`, `3: [SEP]`, `4: [MASK]`, `5: [MASK_DIAC]`, `6: [SPACE]` |
   | `7 .. 21` | 15 | **Diacritic Classes** | `7: ∅`, `8: َ`, `9: ُ`, `10: ِ`, `11: ْ`, `12: ّ`, `13: ً`, `14: ٌ`, `15: ٍ`, `16: َّ`, `17: ُّ`, `18: ِّ`, `19: ًّ`, `20: ٌّ`, `21: ٍّ` |
   | `22 .. 81` | 60 | **Surface Base Chars** | `22: ل`, `23: ا`, `24: ن`, `25: ي`, `26: ب`, `27: م`, `28: ع`, `29: ه`, ..., `81: ۥ` (sorted by `-freq, ord`) |
   | `82 .. 31999` | 31,918 | **BPE Subword Merges** | `82: ال`, `83: له`, `84: بن`, `85: عن`, `86: نا`, `87: الله`, `88: قال`, `89: حد`, ... (max token length = `11` chars) |

   - `tokenizer/tokenizer_metadata.json` exports `vocab_size=32000`, `special_tokens`, `diac_id_min=7`, `diac_id_max=21`, `diac_classes=15`, `none_diac_id=7`, `surface_rand_min=22`, `diac_symbols`, `diac_id_to_str`, `case_diac_ids`, `presplit_to_unified`, `num_surface_chars=60`, `num_bpe_merges=31918`.

---

### 3.5 Step 6 — Dual-Stream Sentence Encoding (`*_encoded.jsonl`)

Every sentence from `train.txt`, `val.txt`, `test.txt` is encoded into JSONL records with three aligned fields:
- `token_ids`: `List[int]` of length $L \le 512$
- `token_diacs`: `List[List[int]]` of length $L$, where entry $i$ contains the list of character-slot diacritic IDs for token $i$ (length $\in [1, 11]$ in the Hadith corpus; bounded by `MAX_DIACS_PER_TOKEN = 16`)
- `word_ids`: `List[int]` of length $L$, mapping subword tokens belonging to the same whitespace word to the same $0$-based integer `wi`, and special tokens (`[CLS]`, `[SPACE]`, `[SEP]`) to `-1`.

#### Exact Verified Encoding Algorithm (0/33,738 Mismatches Against Existing JSONLs)
```python
token_ids = [2]        # [CLS]
token_diacs = [[2]]
word_ids = [-1]
wi = 0

for raw_word in line.strip().split():
    surf_w, presplit_ids = presplit_clean(raw_word)  # skips leading diacritics before 1st base char
    if not surf_w:
        continue  # skips standalone diacritic tokens without incrementing wi
    enc = tokenizer.encode(surf_w)
    if not enc.ids:
        continue

    char_offset = 0
    for tid, piece in zip(enc.ids, enc.tokens):
        p_len = len(piece)
        slot_ids = [presplit_to_unified.get(pid, 7) for pid in presplit_ids[char_offset : char_offset + p_len]][:16]
        char_offset += p_len
        if not slot_ids:
            slot_ids = [7]
        token_ids.append(tid)
        token_diacs.append(slot_ids)
        word_ids.append(wi)

    # Explicit [SPACE] token (ID 6) appended after EVERY valid word (including the last word before [SEP])
    token_ids.append(6)
    token_diacs.append([6])
    word_ids.append(-1)
    wi += 1

token_ids.append(3)    # [SEP]
token_diacs.append([3])
word_ids.append(-1)

# Truncation to MAX_LENGTH = 512
if len(token_ids) > 512:
    token_ids = token_ids[:512]
    token_diacs = token_diacs[:512]
    word_ids = word_ids[:512]
    token_ids[-1] = 3
    token_diacs[-1] = [3]
    word_ids[-1] = -1
```

#### Empirical Properties of the Encoded Splits
- `train_encoded.jsonl`: `26,990` sequences, `4,220,531` total tokens (`2,104,401` non-special tokens, `2,062,150` `[SPACE]` ID `6` tokens, `0` ID `5` tokens, `0` `[UNK]` tokens), `380` sequences truncated to length `512`, max slot count per token = `11`.
- `val_encoded.jsonl`: `3,373` sequences, `255,917` ID `6` tokens, `0` ID `5`, `0` `[UNK]`, `44` sequences at length `512`, max slots = `11`.
- `test_encoded.jsonl`: `3,375` sequences, `256,684` ID `6` tokens, `0` ID `5`, `0` `[UNK]`, `46` sequences at length `512`, max slots = `11`.

---

### 3.6 Critical Implementation Detail: ID 5 vs. ID 6 Constants Drift

> [!IMPORTANT]
> There is an exact code-level discrepancy between the **tokenizer artifacts** and **`src/core/constants.py`** that directly affects Phase 1 masking, Phase 1–2 diacritic masking, and Phase 3 space handling. Reproducing the exact project requires understanding both sides:

- **In `train_tokenizer.py`, `unified_tokenizer_bpe.json`, `tokenizer_metadata.json`, and `*_encoded.jsonl`:**
  `5` = `[MASK_DIAC]`, `6` = `[SPACE]`.
- **In `src/core/constants.py` (imported by `src/core/config.py`, and NOT overwritten by `sync_with_tokenizer()`):**
  `SPACE_ID = 5`, `MASK_DIAC_ID = 6`.

**Exact Runtime Consequences During Training & Evaluation (`src/data/dataset.py` & `src/models/wordbert.py`):**
1. **`get_special_ids()`** returns `{PAD_ID=0, CLS_ID=2, SEP_ID=3, SPACE_ID=5}` — so token ID `6` (`[SPACE]` in the JSONL) is **not** in `special_ids`.
2. **In Phase 1 (`_mask_phase1`):** Because ID `6` is not in `special_ids`, `[SPACE]` tokens (nearly half of all tokens) are included in the 15% random masking pool! When a `[SPACE]` position is masked:
   - Its `token_labels[i] = 6` **is** valid, so `MLMHead` is trained to predict `[SPACE]` (`6`) in Phase 1.
   - Its `diac_labels[i, 0] = 6` is `< DIAC_ID_MIN (7)`, so `ArabicWordBERTForPretraining.forward` sets `shifted = -1` (`ignore_index`) — **zero diacritic loss** is incurred at `[SPACE]` positions.
   - However, `compute_accuracy_metrics` requires `valid_per_token > 0` for `token_diac_ok`, which evaluates to `False` when `diac_labels` has only `6`. Thus Phase 1 logged `val_acc_diac` (~36.6%) and `val_acc_full` (~33.8%) are deflated because ~49% of masked positions are `[SPACE]`!
3. **In Phase 2 (`_mask_phase2`):** `get_word_groups()` iterates over `word_ids` and skips `wid < 0`. Because every `[SPACE]` has `word_ids == -1`, `[SPACE]` is **excluded** from Phase 2 Whole-Word Masking. (This causes `val_acc_diac` to jump immediately from ~54% to ~71.5% at step 10,500.)
4. **In Phases 1 & 2 (`_apply_8010_diac`):** When replacing diacritics with `[MASK_DIAC]` (80% probability), `_apply_8010_diac` fills slots with `C.MASK_DIAC_ID = 6`. Thus embedding vector row `6` of `SharedEmbedding` serves simultaneously as the `[SPACE]` surface/diacritic token embedding and as the masked-diacritic token embedding during Phases 1–2.
5. **In Phase 3 (`_mask_phase3`):** `tids[i] not in {0, 2, 3, 5}` is `True` at `[SPACE]` (`6`) positions, so `[SPACE]` input diacritic slot `[6]` is overwritten with `[NONE_DIAC_ID] = [7]`, and `dlabs[i]` receives `[6]` (which `forward` masks to `-1`, incurring zero diacritic loss).
6. **At Inference (`src/pipelines/diacritize.py` & `evaluate_full_datasets.py`):** Both explicitly auto-detect `space_id = 6` from `val_encoded.jsonl` (or `MODEL_DEFAULT_SPACE_ID["FDA_Hadith_Benchmark"] = 6`) and feed `tids = 6, token_diacs = [6]` at word boundaries.

---

## 4. Model Architecture: Embeddings, DeBERTa Encoder, and Heads

### 4.1 High-Level Architecture Diagram

```mermaid
flowchart TD
    TIDS["token_ids [B, L]"] --> SE["SharedEmbedding E (32000 x 512, padding_idx=0)"]
    TDIACS["token_diacs [B, L, S=16]"] --> SE

    SE -->|"e_word [B, L, 512]"| FUS["ConcatProjectionFusion\nLinear(1024->512) -> LayerNorm(1e-7) -> Dropout(0.1)"]
    SE -->|"diac_embeds [B, L, S, 512]"| CAT["Concat along last dim\n[diac_embeds || pos_embeds] [B, L, S, 1024]"]
    CPOS["char_pos_embed (16 x 512, std=0.02)"] -->|"pos_embeds [1, 1, S, 512]"| CAT

    CAT --> MLP["diac_pos_mlp\nLinear(1024->512) -> GELU -> Linear(512->512)"]
    MLP --> ZMASK["Zero-Leakage Padding Mask\n* (token_diacs != 0)"]
    ZMASK --> SUM["Sum over slots dim=2\ne_diacs [B, L, 512]"]
    SUM --> FUS

    FUS -->|"x_0 [B, L, 512]"| ENC["6x DebertaLayer (Pre-LN)\nShared RelativePositionEmbedding (1024 x 512)\nDisentangled Self-Attention (8 heads, d_k=64) + FFN (2048)"]
    ENC --> FNORM["final_norm: LayerNorm(512, eps=1e-7)\nh_final [B, L, 512]"]

    FNORM --> MLM["MLMHead\nLinear(512->512) -> GELU -> LN -> Linear(512->32000)\ntoken_logits [B, L, 32000]"]
    FNORM --> DIAC["MultiDiacHead\nSlotEmbed(16x512) + Dense(512->512) -> GELU -> LN -> Linear(512->15)\ndiac_logits [B, L, 16, 15]"]
```

---

### 4.2 How the Single Fused Embedding Is Produced (`src/models/embeddings.py`)

Given batch tensors `token_ids` $\in \mathbb{Z}^{B \times L}$ and padded diacritic slot tensor `token_diacs` $\in \mathbb{Z}^{B \times L \times S}$ (where $S = \text{MAX\_DIACS\_PER\_TOKEN} = 16$, unused character slots padded with `PAD_ID = 0`):

1. **Shared Embedding Matrix (`SharedEmbedding`):**
   A single lookup table $\mathbf{E} \in \mathbb{R}^{32000 \times 512}$ (`padding_idx = 0`, so row `0` stays fixed at $\mathbf{0}$) embeds **both** surface subword tokens and diacritic symbols into the same 512-D space:
   $$\mathbf{e}_{\text{word}} = \mathbf{E}[\text{token\_ids}] \in \mathbb{R}^{B \times L \times 512}$$
   $$\mathbf{e}_{\text{diac\_slot}} = \mathbf{E}[\text{token\_diacs}] \in \mathbb{R}^{B \times L \times S \times 512}$$
   *(Verification note: `resolve_max_chars_per_token()` computes $\max(\text{max token char len in vocab} = 11,\; \text{MAX\_DIACS\_PER\_TOKEN} = 16) = 16$. If `token_diacs.size(-1) > 16`, it asserts all discarded trailing slots equal `PAD_ID = 0` and truncates to `16`.)*

2. **Within-Token Character Position Embeddings (`char_pos_embed`):**
   A learnable table $\mathbf{P}_{\text{char}} \in \mathbb{R}^{16 \times 512}$ (explicitly initialized via `nn.init.normal_(weight, mean=0.0, std=0.02)`) encodes the intra-token character index $s \in \{0, 1, \dots, S-1\}$:
   $$\mathbf{p}_s = \mathbf{P}_{\text{char}}[s] \in \mathbb{R}^{512}$$
   Broadcast to `[1, 1, S, 512]` and expanded to `[B, L, S, 512]`.

3. **Non-Linear Diacritic–Position Coupling (`diac_pos_mlp`):**
   Each slot's diacritic embedding is concatenated with its within-token character position embedding and passed through a 2-layer GELU MLP:
   $$\mathbf{u}_{b,l,s} = \left[\mathbf{e}_{\text{diac\_slot}}[b,l,s] \;\Vert\; \mathbf{p}_s\right] \in \mathbb{R}^{1024}$$
   $$\mathbf{h}_{b,l,s} = \mathbf{W}_2 \, \text{GELU}\!\left(\mathbf{W}_1 \mathbf{u}_{b,l,s} + \mathbf{b}_1\right) + \mathbf{b}_2 \in \mathbb{R}^{512}$$
   where $\mathbf{W}_1 \in \mathbb{R}^{512 \times 1024}$ and $\mathbf{W}_2 \in \mathbb{R}^{512 \times 512}$.

4. **Zero-Leakage Padding Mask & Slot Summation:**
   Even though $\mathbf{E}[0] = \mathbf{0}$ for padded slots (`token_diacs == 0`), $\mathbf{p}_s \neq \mathbf{0}$ and bias $\mathbf{b}_1, \mathbf{b}_2 \neq \mathbf{0}$ would cause padded slots to leak non-zero vectors into the sum. Therefore, `WordBERTEmbedding` explicitly masks padded slots **after** `diac_pos_mlp` and then sums over the slot axis `dim=2`:
   $$\tilde{\mathbf{h}}_{b,l,s} = \mathbf{h}_{b,l,s} \odot \mathbb{I}(\text{token\_diacs}_{b,l,s} \neq 0)$$
   $$\mathbf{e}_{\text{diacs}}[b,l] = \sum_{s=0}^{S-1} \tilde{\mathbf{h}}_{b,l,s} \in \mathbb{R}^{512}$$

   *What happens at special token positions (`[CLS]`, `[SPACE]`, `[SEP]`)*?
   - `[CLS]`: `token_ids = 2`, `token_diacs = [2, 0, ..., 0]` $\rightarrow$ slot `0` couples $\mathbf{E}[2]$ with $\mathbf{p}_0$; slots `1..15` are masked to `0`.
   - `[SPACE]`: `token_ids = 6`, `token_diacs = [6, 0, ..., 0]` (or `[7, 0, ..., 0]` in Phase 3) $\rightarrow$ slot `0` active; slots `1..15` masked to `0`.
   - `[PAD]`: `token_ids = 0`, `token_diacs = [0, ..., 0]` $\rightarrow$ $\mathbf{e}_{\text{word}} = \mathbf{0}$, $\mathbf{e}_{\text{diacs}} = \mathbf{0}$.

5. **Concat-Projection Fusion (`ConcatProjectionFusion`):**
   The surface vector $\mathbf{e}_{\text{word}}$ and pooled diacritic vector $\mathbf{e}_{\text{diacs}}$ are concatenated along the feature dimension ($512 + 512 = 1024$), linearly projected back to `d_model = 512`, normalized, and dropped out to form the single fused transformer input embedding $\mathbf{x}_0$:
   $$\mathbf{x}_0 = \text{Dropout}_{0.1}\!\left(\text{LayerNorm}_{\epsilon=10^{-7}}\!\left(\mathbf{W}_{\text{proj}}\!\left[\mathbf{e}_{\text{word}} \;\Vert\; \mathbf{e}_{\text{diacs}}\right] + \mathbf{b}_{\text{proj}}\right)\right) \in \mathbb{R}^{B \times L \times 512}$$
   where $\mathbf{W}_{\text{proj}} \in \mathbb{R}^{512 \times 1024}$ and $\mathbf{b}_{\text{proj}} \in \mathbb{R}^{512}$.

---

### 4.3 Detailed DeBERTa Encoder Architecture (`src/models/layers.py` & `wordbert.py`)

`ArabicWordBERT` stacks **`N_LAYERS = 6`** identical **`DebertaLayer`** blocks in **Pre-LN** configuration, followed by **`final_norm = LayerNorm(512, eps=1e-7)`**, sharing a single **`RelativePositionEmbedding`** module across all 6 layers.

#### 1. Shared Relative Position Embedding (`RelativePositionEmbedding`)
- Parameter table: `nn.Embedding(2 * 512, 512)` = `(1024, 512)`.
- For sequence length $L$:
  $$\text{positions} = [0, 1, \dots, L-1]$$
  $$\delta(i, j) = \text{clamp}(j - i,\; -511,\; +511) + 511 \in \{0, \dots, 1022\}$$
  $$\mathbf{R} = \text{RelEmb}[\delta] \in \mathbb{R}^{L \times L \times 512}$$
  *(Exact code indexing: `positions.unsqueeze(0) - positions.unsqueeze(1)`, so entry `[i, j]` encodes `j - i`; index `1023` in the 1024-row table is never accessed.)*

#### 2. Disentangled Self-Attention (`DisentangledSelfAttention`)
- Hyperparameters: $d_{\text{model}} = 512$, $H = 8$ heads, $d_k = 512 / 8 = 64$, scale factor $s_{\text{attn}} = \sqrt{3 \cdot d_k} = \sqrt{192} \approx 13.8564$.
- Projections per layer:
  - Content Q, K, V, O: `nn.Linear(512, 512)` (**with bias**).
  - Position projections: `pos_key_proj = nn.Linear(512, 512, bias=False)` and `pos_query_proj = nn.Linear(512, 512, bias=False)`.
- Given normalized hidden input $\mathbf{h} \in \mathbb{R}^{B \times L \times 512}$:
  - Split heads: $\mathbf{Q}, \mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times 8 \times L \times 64}$.
  - Project shared relative embedding $\mathbf{R} \in \mathbb{R}^{L \times L \times 512}$:
    $$\mathbf{P}_K = \text{pos\_key\_proj}(\mathbf{R}) \xrightarrow{\text{view + permute}} [8, L, L, 64]$$
    $$\mathbf{P}_Q = \text{pos\_query\_proj}(\mathbf{R}) \xrightarrow{\text{view + permute}} [8, L, L, 64]$$
  - Compute the three disentangled attention terms (**exact `einsum` contractions in `src/models/layers.py`**):
    $$\text{c2c}_{b,h,i,j} = \sum_{d=0}^{63} \mathbf{Q}_{b,h,i,d}\,\mathbf{K}_{b,h,j,d}$$
    $$\text{c2p}_{b,h,i,j} = \sum_{d=0}^{63} \mathbf{Q}_{b,h,i,d}\,\mathbf{P}_{K}[h, i, j, d]$$
    $$\text{p2c}_{b,h,i,j} = \sum_{d=0}^{63} \mathbf{P}_{Q}[h, i, j, d]\,\mathbf{K}_{b,h,j,d}$$
    $$\mathbf{S}_{b,h,i,j} = \frac{\text{c2c}_{b,h,i,j} + \text{c2p}_{b,h,i,j} + \text{p2c}_{b,h,i,j}}{\sqrt{3 \cdot 64}}$$
  - Padding mask fill (FP16-safe): where `~attention_mask` (`[B, 1, 1, L]`), set $\mathbf{S}$ to `torch.finfo(scores.dtype).min / 2`.
  - Attention weights & context:
    $$\mathbf{A} = \text{Dropout}_{0.1}\!\left(\text{softmax}(\mathbf{S}, \text{dim}=-1)\right), \qquad \text{out} = \mathbf{W}_O\big(\text{MergeHeads}(\mathbf{A}\mathbf{V})\big) + \mathbf{b}_O$$

#### 3. Pre-LN Transformer Layer (`DebertaLayer`)
For each layer $\ell \in \{0, \dots, 5\}$:
$$\mathbf{x}' = \mathbf{x} + \text{Dropout}_{0.1}\!\Big(\text{DisentangledSelfAttention}\big(\text{LayerNorm}_{\text{attn}}(\mathbf{x}),\, \text{attention\_mask}\big)\Big)$$
$$\mathbf{h}_{\text{ff}} = \text{Dropout}_{0.1}\!\Big(\mathbf{W}_{\text{ff2}}\big(\text{GELU}(\mathbf{W}_{\text{ff1}}\,\text{LayerNorm}_{\text{ff}}(\mathbf{x}') + \mathbf{b}_{\text{ff1}})\big) + \mathbf{b}_{\text{ff2}}\Big)$$
$$\mathbf{x}_{\ell+1} = \mathbf{x}' + \mathbf{h}_{\text{ff}}$$
where $\mathbf{W}_{\text{ff1}} \in \mathbb{R}^{2048 \times 512}$, $\mathbf{W}_{\text{ff2}} \in \mathbb{R}^{512 \times 2048}$, and all `LayerNorm` modules use `eps = 1e-7`.

After layer 5, `ArabicWordBERT` applies:
$$\mathbf{H} = \text{final\_norm}(\mathbf{x}_6) \in \mathbb{R}^{B \times L \times 512}$$

---

### 4.4 Dual Output Heads (`src/models/heads.py`)

1. **Surface MLM Head (`MLMHead`):**
   $$\text{token\_logits} = \mathbf{W}_{\text{dec}}\,\text{LayerNorm}_{\epsilon=10^{-7}}\!\left(\text{GELU}(\mathbf{W}_{\text{dense}}\mathbf{H} + \mathbf{b}_{\text{dense}})\right) + \mathbf{b}_{\text{dec}} \in \mathbb{R}^{B \times L \times 32000}$$
   - Note: `mlm_head.decoder.weight` (`32000 x 512`) is **NOT weight-tied** to `shared_embedding.embedding.weight`.

2. **Multi-Slot Diacritic Head (`MultiDiacHead`, aliased as `DiacHead`):**
   Predicts all $S = 16$ character diacritic slots for every token position simultaneously, outputting logits over `DIAC_CLASSES = 15` classes (`0..14`, corresponding to Unified IDs `7..21`).
   - Learnable slot embedding: `slot_embed` $\in \mathbb{R}^{16 \times 512}$.
   - Factored dense computation (mathematically identical to applying `dense` to `hidden.unsqueeze(2) + slot_embed`, with $16\times$ fewer hidden matrix FLOPs):
     $$\mathbf{h}_{\text{proj}} = \mathbf{H}\,\mathbf{W}_{\text{dense}}^\top \in \mathbb{R}^{B \times L \times 512} \quad (\text{no bias})$$
     $$\mathbf{s}_{\text{proj}} = \mathbf{W}_{\text{dense}}\,\text{slot\_embed}([0..15])^\top + \mathbf{b}_{\text{dense}} \in \mathbb{R}^{16 \times 512} \quad (\text{includes bias})$$
     $$\mathbf{z}_{b,l,s} = \text{LayerNorm}_{\epsilon=10^{-7}}\!\left(\text{GELU}(\mathbf{h}_{\text{proj}}[b,l] + \mathbf{s}_{\text{proj}}[s])\right) \in \mathbb{R}^{512}$$
     $$\text{diac\_logits} = \mathbf{W}_{\text{diac}}\mathbf{z} + \mathbf{b}_{\text{diac}} \in \mathbb{R}^{B \times L \times 16 \times 15}$$

---

### 4.5 Exact Parameter Breakdown & Weight Initialization

| Module | Sub-tensors | Exact Parameter Count |
| :--- | :--- | ---: |
| `encoder.shared_embedding` | `embedding.weight (32000, 512)` | 16,384,000 |
| `encoder.embedding` | `char_pos_embed (16, 512)` + `diac_pos_mlp (1024→512→512)` + `fusion.proj (1024→512)` + `fusion.layer_norm` | 1,321,472 |
| `encoder.rel_pos_embed` | `embedding.weight (1024, 512)` | 524,288 |
| `encoder.layers[0..5]` (×6) | Per layer: `q,k,v,o` (1,050,624) + `pos_key,pos_query` (524,288) + `2x LN` (2,048) + `ff1,ff2` (2,099,712) = 3,676,672 | 22,060,032 |
| `encoder.final_norm` | `weight (512)` + `bias (512)` | 1,024 |
| `mlm_head` | `dense (512→512)` + `layer_norm` + `decoder (512→32000)` | 16,679,680 |
| `diac_head` | `slot_embed (16, 512)` + `dense (512→512)` + `layer_norm` + `decoder (512→15)` | 279,567 |
| **Total (`ArabicWordBERTForPretraining`)** | — | **57,250,063** |

**Initialization:** Only `char_pos_embed.weight` uses explicit `nn.init.normal_(mean=0.0, std=0.02)`. All other `nn.Embedding` weights use PyTorch's default $\mathcal{N}(0, 1)$ (with `SharedEmbedding` row `0` zeroed via `padding_idx=0`), all `nn.Linear` layers use PyTorch default Kaiming uniform, and all `nn.LayerNorm` layers initialize `weight=1, bias=0`.

---

## 5. Prediction Objectives, 3-Phase Curriculum & Loss Calculation

### 5.1 What the Model Predicts

1. **Surface Lexical Prediction (`MLMHead`):** Predicts the original BPE token ID ($0 \dots 31999$) at masked subword positions. Active in **Phase 1**, **Blend 1→2**, **Phase 2**, and Phase-2 batches of **Blend 2→3**. Disabled (`token_labels = -1`) in **Phase 3**.
2. **Multi-Slot Character Diacritic Prediction (`MultiDiacHead`):** For every character slot $s \in \{0, \dots, \text{len}(\text{piece})-1\}$ inside a subword token, predicts class index $c \in \{0, \dots, 14\}$ corresponding to Unified Diacritic ID $c + 7 \in \{7, \dots, 21\}$ (`∅`, `َ`, `ُ`, `ِ`, `ْ`, `ّ`, `ً`, `ٌ`, `ٍ`, `َّ`, `ُّ`, `ِّ`, `ًّ`, `ٌّ`, `ٍّ`).
   - In **Phases 1 & 2**, it predicts diacritic slots **only at the masked token positions**.
   - In **Phase 3 (and inference)**, it predicts diacritic slots **simultaneously for 100% of non-special tokens in the entire unvocalized sentence**.

---

### 5.2 Exact 35,000-Step Curriculum Schedule (`src/data/dataset.py` & `config.py`)

Because `TOTAL_STEPS = 35000 >= 21000`, `get_curriculum_stage(step, total_steps)` uses explicit step boundaries (`0`-indexed loop step `step in 0..34999` during training; `current_step = step + 1` for logging/validation):

| Curriculum Stage | Step Range (`step`) | Duration | Batch Masking Selection (`get_phase(step)`) |
| :--- | :---: | :---: | :--- |
| **`phase1`** | `0 .. 8,999` | 9,000 steps (~25.7%) | Always `phase1` (Random Token MLM) |
| **`blend_1_2`** | `9,000 .. 10,499` | 1,500 steps (~4.3%) | `phase1` with $p = 0.50$, else `phase2` |
| **`phase2`** | `10,500 .. 19,499` | 9,000 steps (~25.7%) | Always `phase2` (Whole-Word Masking) |
| **`blend_2_3`** | `19,500 .. 20,999` | 1,500 steps (~4.3%) | `phase3` with $p = \frac{\text{step} - 19500}{1500}$, else `phase2` |
| **`phase3`** | `21,000 .. 34,999` | 14,000 steps (40.0%) | Always `phase3` (100% Full-Sequence Diacritization) |

> **Per-Batch Sampling Behavior in Blends:** In `ArabicCollator`, `phase = self.phase_fn(self._step)` is evaluated **once per micro-batch** (`batch_size=32`), and `train.py` runs `g_accum = 4` micro-batches per optimizer step. Therefore, during `blend_1_2` and `blend_2_3`, each micro-batch is wholly `phase1`, `phase2`, or `phase3`, and the 4 micro-batch losses are averaged via `/ 4` before optimizer update. Collator masking inside each micro-batch uses `rng = random.Random(42 + self._step)`.

---

### 5.3 Detailed Masking Mechanics & Loss Formula Per Phase

#### Common Cross-Entropy & Label Shifting (`ArabicWordBERTForPretraining.forward`)
Both heads use `nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.1)`:
- **Surface Loss ($\mathcal{L}_{\text{surface}}$):**
  If `any(token_labels != -1)`:
  $$\mathcal{L}_{\text{surface}} = \text{CrossEntropy}_{\epsilon=0.1}\big(\text{token\_logits.reshape}(-1, 32000),\; \text{token\_labels.reshape}(-1)\big)$$
  Otherwise $\mathcal{L}_{\text{surface}} = 0.0$.
- **Diacritic Loss ($\mathcal{L}_{\text{diac}}$):**
  Raw `diac_labels` $\in \mathbb{Z}^{B \times L \times 16}$ are initialized to `-1` everywhere except active slots:
  ```python
  shifted = torch.full_like(diac_labels, -1)
  valid_mask = (diac_labels >= 7) & (diac_labels <= 21)
  shifted[valid_mask] = diac_labels[valid_mask] - 7
  ```
  If `any(diac_labels != -1)` (and valid targets exist in `[7..21]`):
  $$\mathcal{L}_{\text{diac}} = \text{CrossEntropy}_{\epsilon=0.1}\big(\text{diac\_logits.reshape}(-1, 15),\; \text{shifted.reshape}(-1)\big)$$
- **Joint Total Loss ($\mathcal{L}$):**
  $$\mathcal{L} = \begin{cases} \frac{1}{2}\big(\mathcal{L}_{\text{surface}} + \mathcal{L}_{\text{diac}}\big) & \text{if } \exists\, \text{token\_labels} \neq -1 \text{ and } \exists\, \text{diac\_labels} \neq -1 \\[6pt] \mathcal{L}_{\text{surface}} & \text{if only } \text{token\_labels} \neq -1 \\[6pt] \mathcal{L}_{\text{diac}} & \text{if only } \text{diac\_labels} \neq -1 \end{cases}$$

---

#### Phase 1 (`phase1`): Dual-Stream Random Token MLM (Steps 0–8,999)
- **Target Selection:** Let `valid` be all indices $i$ where `token_ids[i] not in {0, 2, 3, 5}`. Select $n_{\text{mlm}} = \min(\max(1, \lceil 0.15 \cdot |\text{valid}| \rceil), |\text{valid}|)$ random positions after `rng.shuffle(valid)`.
- **Dual-Stream 80/10/10 Perturbation (drawn independently for surface and diacritic streams at each selected $i$):**
  - Save targets: `token_labels[i] = tids[i]`, `diac_labels[i] = list(tdiacs[i])`.
  - Surface `_apply_8010_surface`:
    - $80\%$: replace with `MASK_SURFACE_ID = 4` (`[MASK]`)
    - $10\%$: keep original `tids[i]`
    - $10\%$: replace with `rng.randint(22, 31999)` (`SURFACE_RAND_MIN = max(22, 21+1) = 22`)
  - Diacritics `_apply_8010_diac`:
    - $80\%$: replace all slots with `[C.MASK_DIAC_ID] * len(slots)` (`[6, ..., 6]`)
    - $10\%$: keep original `tdiacs[i]`
    - $10\%$: replace each slot independently with `rng.randint(7, 21)`
- **Loss:**
  $$\mathcal{L}_{\text{P1}} = \frac{1}{2}\left(\mathcal{L}_{\text{surface}} + \mathcal{L}_{\text{diac}}\right)$$
  *(Note: For any selected `[SPACE]` ID `6` position, `token_labels` contributes to $\mathcal{L}_{\text{surface}}$, while `diac_labels` slot `[6]` falls outside `[7..21]` and is ignored in $\mathcal{L}_{\text{diac}}$.)*

#### Blend 1 → 2 (`blend_1_2`): Stochastic Linear Mixing (Steps 9,000–10,499)
- Each micro-batch runs either `_mask_phase1` ($p=0.50$) or `_mask_phase2` ($p=0.50$).
- **Loss on every micro-batch:** $\mathcal{L} = \frac{1}{2}(\mathcal{L}_{\text{surface}} + \mathcal{L}_{\text{diac}})$.

#### Phase 2 (`phase2`): Whole-Word Masking / WWM (Steps 10,500–19,499)
- **Target Selection:** `get_word_groups(tids, word_ids)` groups consecutive token positions sharing the same non-negative `word_ids[i]` (ignoring `word_ids[i] == -1`, which excludes `[CLS]`, `[SEP]`, `[PAD]`, and all `[SPACE]` ID `6` tokens).
- Select $n_{\text{wwm}} = \min(\max(1, \lceil 0.15 \cdot |\text{groups}| \rceil), |\text{groups}|)$ random whole words.
- **Masking:** Every subword token $i$ inside each selected word group is independently corrupted using `_apply_8010_surface` and `_apply_8010_diac`, and both `token_labels[i]` and `diac_labels[i]` are set to gold values.
- **Purpose:** Prevents intra-word subword copying shortcuts and forces syntactic/case-ending (*I'rab*) learning across multi-subword Arabic words.
- **Loss:**
  $$\mathcal{L}_{\text{P2}} = \frac{1}{2}\left(\mathcal{L}_{\text{surface}} + \mathcal{L}_{\text{diac}}\right)$$

#### Blend 2 → 3 (`blend_2_3`): Probability Annealing (Steps 19,500–20,999)
- For micro-batch at `step`, compute $p_{\text{P3}} = \frac{\text{step} - 19500}{1500} \in [0.0, 1.0)$.
- Sample `phase3` with probability $p_{\text{P3}}$, else `phase2`.
- **Loss per micro-batch:** $\frac{1}{2}(\mathcal{L}_{\text{surface}} + \mathcal{L}_{\text{diac}})$ on Phase-2 micro-batches; pure $\mathcal{L}_{\text{diac}}$ on Phase-3 micro-batches.

#### Phase 3 (`phase3`): Full-Sequence Diacritization (Steps 21,000–34,999)
- **Surface Stream:** **100% Unmasked.** Every original `token_ids[i]` is kept intact; `token_labels` is `-1` everywhere.
- **Diacritic Stream:** For all indices $i$ where `tids[i] not in {0, 2, 3, 5}` and `len(tdiacs[i]) > 0`:
  - `diac_labels[i] = list(tdiacs[i])` (100% gold diacritics for all active character slots)
  - `tdiacs[i] = [7] * len(tdiacs[i])` (replaced with `NONE_DIAC_ID = 7`, simulating completely unvocalized Arabic text)
- **Loss:** Because `token_labels` is all `-1` (`has_surface == False`), `ArabicWordBERTForPretraining.forward` sets:
  $$\mathcal{L}_{\text{P3}} = \mathcal{L}_{\text{diac}} \qquad (\mathcal{L}_{\text{surface}} = 0.0)$$
- *(Note on theoretical loss floor: With 15 classes and `label_smoothing=0.1`, the uniform-smoothed target entropy minimum for `CrossEntropyLoss` is $-(0.9 + \frac{0.1}{15})\ln(0.9 + \frac{0.1}{15}) - 14 \cdot \frac{0.1}{15}\ln(\frac{0.1}{15}) \approx 0.5565$. Final Phase-3 training loss converges to `0.58348` and validation loss to `0.60244`.)*

---

## 6. Optimization, Training Loop & Checkpointing (`src/pipelines/train.py`)

### 6.1 Exact Training Hyperparameters

| Parameter | Value | Implementation Detail |
| :--- | :---: | :--- |
| `SEED` | `42` | `random.seed(42)`, `torch.manual_seed(42)`, `torch.cuda.manual_seed_all(42)`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, DataLoader `Generator().manual_seed(42)` |
| `BATCH_SIZE` / `GRAD_ACCUM` | `32` / `4` | Effective batch size = `128` sequences/step; train DataLoader `shuffle=True`, infinite cyclic iterator |
| `Optimizer` | `AdamW` | `lr=1e-4`, default `betas=(0.9, 0.999)`, `eps=1e-8`; `weight_decay=0.0` if param name contains `"bias"`, `"layer_norm"`, or `"LayerNorm"`, else `0.01` |
| `LR Schedule` | Warmup + Cosine | Linear warmup `step / 1000` for `step < 1000`, then `0.5 * (1 + cos(pi * (step - 1000) / 34000))` decaying to `0.0` at step `35,000` |
| `GRAD_CLIP` | `1.0` | `clip_grad_norm_(model.parameters(), 1.0)` after `scaler.unscale_(optimizer)` |
| `FP16` / `GRAD_CKPT` | `True` / `True` | `torch.amp.autocast("cuda")` + `GradScaler("cuda")`; per-layer `checkpoint(..., use_reentrant=False)` |
| `EVAL_EVERY` | `500` | Evaluates `50` validation batches (`1,600` unshuffled validation sentences) at `current_step = step + 1` (`500, 1000, ..., 35000`) |
| `PATIENCE` / `P2_PATIENCE` | `8` / `10` | Defined in `config.py`, **not enforced** in `train.py` (training always completes all `35,000` steps) |
| Layer Freezing | None | `freeze_layers` exists on `ArabicWordBERT` but is never invoked in `train.py` |

### 6.2 Checkpointing Behavior (Important Reproduction Detail)
Every `500` steps (and at `35,000`), `train.py` writes `latest_checkpoint.pt`, tracks `best_val_loss` overall (`best_model.pt`), and tracks stage-local bests (`checkpoint_phase1_best.pt`, `checkpoint_phase2_best.pt`, `checkpoint_phase3_best.pt`).
- **Resume Note:** On resume (`resume=True`), `best_val_loss` is restored from `latest_checkpoint.pt`, whereas `best_val_loss_stage1/2/3` are initialized to `float("inf")` at the start of `train_pipeline()`. Because entering `"phase3"` updates `best_model.pt` whenever `v_loss < best_val_loss_stage3`, resuming during Phase 3 causes the next `v_loss < inf` improvement within that resumed session to update `best_model.pt` alongside `checkpoint_phase3_best.pt`. In the recorded run, step `33,000` achieved the lowest validation loss (`0.60234`), and after a session resume before step `33,050`, step `35,000` (`val_loss = 0.60244`) became the saved `best_model.pt` and `checkpoint_phase3_best.pt`.

---

## 7. Inference & Evaluation Pipelines

### 7.1 End-to-End Unvocalized Diacritization (`src/pipelines/diacritize.py` & `evaluate_full_datasets.py`)

Given raw undiacritized (or stripped) Arabic text:
1. **Detect `[SPACE]` ID:** Read `tokenizer/val_encoded.jsonl` (first 50 lines) to confirm whether `[SPACE]` is `5` or `6` — resolves to **`6`** for `FDA_Hadith_Benchmark`.
2. **Clause Splitting:** Split text by whitespace into words, encode each word with `unified_tokenizer_bpe.json` (`enc.ids`, `enc.tokens`, `enc.offsets`), and if total sequence tokens `2 + sum(len(we)) + (num_words - 1) > 470` (`min(470, MAX_LENGTH - 10)`), split into `<= 470`-token clauses (preferring breaks after words ending in `.`, `،`, `؛`, `!`, `؟`, `:` once `cnt >= 280`).
3. **Construct Unvocalized Model Inputs:**
   - Prepend `[CLS]` (`token_ids = 2`, `token_diacs = [2]`).
   - For each BPE piece `(tid, piece, st, en, is_unk)`:
     - Append `tid` to `token_ids`.
     - Append `[NONE_DIAC_ID] * (1 if is_unk else len(piece))` = `[7, ..., 7]` to `token_diacs`.
   - Between words (`wi < len(words) - 1`), append `[SPACE]` (`token_ids = 6`, `token_diacs = [6]`).
   - Append `[SEP]` (`token_ids = 3`, `token_diacs = [3]`).
4. **Forward & Multi-Slot Decoding:**
   - Run `model(token_ids, token_diacs, attention_mask)` and take `pred_slots = diac_logits.argmax(dim=-1)` (`[B, L, 16]` in `0..14`).
   - For each non-space token at position `tok_idx`:
     - If `is_unk`: emit original character slice `word[st:en]` unchanged (never emit literal `"[UNK]"`).
     - Else for each character `char_idx, ch` in `piece`: look up `raw_diac_id = 7 + pred_slots[tok_idx][min(char_idx, 15)]`, map via `diac_id_to_str` (converting `"none"` / `"∅"` at ID `7` to `""`), and emit `ch + diac_mark`.
   - Rejoin subwords into words, words with `" "`, and clauses with `" "`.

### 7.2 Distinction Between the Two Evaluation Suites

| Pipeline | Input Fed to `token_diacs` | Purpose & Metrics |
| :--- | :--- | :--- |
| **`src/pipelines/evaluate.py`** (`evaluate.py`) | **Gold `token_diacs`** from `*_encoded.jsonl` (`ArabicCollator(phase_fn=None)`, no masking) | Diagnostic token/slot head alignment check (*In-Context Gold Tokens Reference*): `Diac Slot Accuracy (All)`, `Slot-0 Accuracy`, `Case-Ending Accuracy`, `Token Diacritic Accuracy`, `Top-1/5/10 Surface Accuracy`. |
| **`evaluate_full_datasets.py` / `evaluate_der_wer.py`** | **All `NONE_DIAC_ID = 7`** (`strip_diacritics(gold_line)` $\to$ `diacritize`) | True end-to-end Arabic diacritization benchmark using CATT Buckwalter-normalized Levenshtein edit distance: `Char Diac Acc (100 - DER)`, `Case Ending Acc`, `DER`, `WER`, `DER-NC`, `WER-NC`. |

---

## 8. Verified Reference Metrics (Reproduction Sanity Targets)

### 8.1 Training Curriculum Progression (`checkpoints/train_log.csv` & `training_summary.json`)

| Milestone / Stage | Step | `val_loss` | `val_loss_surface` | `val_loss_diac` | `val_acc_full` | `val_acc_letter` | `val_acc_diac` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 1 Best | 8,000 | 1.51100 | 2.06083 | 0.96116 | 33.83% | 86.41% | 36.65% |
| Blend 1→2 Best | 9,500 | 1.66064 | 2.36490 | 0.95638 | 50.60% | 80.29% | 54.45% |
| Phase 2 Best | 19,000 | 1.64625 | 2.38859 | 0.90391 | 71.56% | 80.02% | 75.47% |
| Blend 2→3 Best | 20,500 | 1.03742 | 0.72212 | 0.81163 | 80.40% | 93.96% | 81.63% |
| Phase 3 Lowest Val Loss | 33,000 | 0.60234 | 0.0 | 0.60234 | 95.81% | 100.00% | 95.81% |
| **Final / `best_model.pt`** | **35,000** | **0.60244** | **0.0** | **0.60244** | **95.82%** | **100.00%** | **95.82%** |

### 8.2 Full-Dataset End-to-End Diacritization Benchmark (`evaluation_results/FDA_Hadith_full_evaluation_results.json`)

Evaluated with `checkpoints/best_model.pt` (`step=35000`, `CUDA Tesla T4 FP32`, `editdistance` backend):

| Dataset | Sentences | Words | Char Diac Acc | Case Ending Acc | DER | WER | DER-NC | WER-NC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hadith (Test)** | 3,375 | 226,957 | **98.64%** | 98.01% | 1.36% | 4.38% | 0.97% | 3.14% |
| **Quran (Test)** | 623 | 7,882 | **84.51%** | 75.39% | 15.49% | 47.50% | 11.37% | 37.81% |
| **Tashkeela (Test)** | 2,498 | 107,289 | **84.76%** | 76.91% | 15.24% | 43.66% | 10.87% | 35.25% |
| **Hadith + Quran (Test)** | 3,998 | 234,839 | **98.12%** | 97.25% | 1.88% | 5.82% | 1.35% | 4.31% |
| **Tashkeela + Hadith (Test)** | 5,873 | 334,246 | **94.09%** | 91.24% | 5.91% | 16.99% | 4.21% | 13.45% |
| **Tashkeela + Hadith + Quran (Test)** | 6,496 | 342,128 | **93.85%** | 90.87% | 6.15% | 17.69% | 4.39% | 14.01% |
| **Poetry / Ashaar (Whole)** | 134,526 | 643,423 | **59.82%** | 49.86% | 40.18% | 93.88% | 33.11% | 85.11% |
| **MSA (Whole)** | 92,753 | 8,251,378 | **75.99%** | 60.58% | 24.01% | 64.55% | 17.49% | 52.95% |

*(Token-stream reference metrics on `test_encoded.jsonl` from `MASTER_COMPARATIVE_REPORT.md`: Diac Slot Accuracy (All) = `99.11%`, Diac Slot-0 Accuracy = `99.50%`, Case-Ending Accuracy = `98.89%`, Token Diacritic Accuracy = `98.71%`.)*

---

## 9. Step-by-Step 100% Reproduction Checklist

1. **Preprocess & Split:** Apply the exact 7-step `preprocess_pipeline` to the raw Hadith corpus and split `80/10/10` with `random.Random(42)` into `data_preprocessed/{train,val,test}.txt`.
2. **Build Dual Streams & FDA Tokenizer:** Run `train_tokenizer.py --train_prep data_preprocessed/train_prep.txt --output_dir tokenizer --vocab_size 32000` (confirming `vocab_size=32000`, `diac_classes=15` at IDs `7..21`, `60` surface chars at `22..81`, `31,918` merges at `82..31999`, and `0..6` = `["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[MASK_DIAC]", "[SPACE]"]`).
3. **Encode Splits into Dual-Stream JSONL:** Apply the verified encoding algorithm from **Section 3.5** (canonical `frozenset` diacritic lookup discarding leading diacritics, skipping empty-surface words, inserting `[SPACE]` ID `6` after every word including before `[SEP]`, truncating at `512` with final `[SEP]`) to generate `tokenizer/{train,val,test}_encoded.jsonl`.
4. **Verify System & Gradients:** Run `python dry_run_audit.py` (8/8 checks passing, `57,250,063` params, `[B, L, 32000]` and `[B, L, 16, 15]` output shapes, non-zero gradients across all modules).
5. **Train:** Execute `python train.py --total_steps 35000 --seed 42 --batch_size 32 --grad_accum 4 --lr 1e-4` (preserving `constants.py` `SPACE_ID=5, MASK_DIAC_ID=6` for exact training behavior parity).
6. **Evaluate & Run Inference:**
   - End-to-end diacritization benchmark: `python evaluate_full_datasets.py --checkpoint checkpoints/best_model.pt`
   - Single-sentence CLI inference: `python diacritize.py --text "انما الاعمال بالنيات" --checkpoint checkpoints/best_model.pt`

