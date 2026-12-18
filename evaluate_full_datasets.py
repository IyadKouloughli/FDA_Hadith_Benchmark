"""Full-Dataset Evaluation Engine for ArabicWordBERT FDA-MLM (Colab GPU & Local CPU Safe).

Evaluates a single trained model (its verified best_model.pt checkpoint) across all 8 full suites:
  1. hadith_test                (3,375 lines  | Hadith test split)
  2. quran_test                 (623 lines    | Quran test split)
  3. tashkeela_test             (2,498 lines  | Tashkeela test split)
  4. hadith_quran_test          (3,998 lines  | Hadith + Quran test split)
  5. tashkeela_hadith_test      (5,873 lines  | Tashkeela + Hadith test split)
  6. tashkeela_hadith_quran_test(6,496 lines  | Tashkeela + Hadith + Quran test split)
  7. msa_full                   (92,753 lines | Whole clean MSA corpus)
  8. poetry_full                (134,526 lines| Whole Poetry/Ashaar corpus)

Design Guarantees:
  - Uses each model's true trained [SPACE] token ID (6 for Hadith & Hadith+Quran; 5 for the other 4),
    verified against tokenizer/val_encoded.jsonl when present.
  - Preserves [UNK] spans via tokenizer offsets (never emits literal "[UNK]" with diacritics).
  - Splits long sentences into <=470-token clauses so no long Hadith/Tashkeela text is truncated.
  - Self-contained exact CATT Levenshtein scorer (DER, WER, DER-NC, WER-NC, Char Acc, Case Acc)
    with zero external ../catt dependency.
  - Deduplicates base test sets (hadith_test, quran_test, tashkeela_test) across union splits cleanly.
  - Checkpoints every chunk (resumable after Colab disconnects) and streams low-RAM batches.
"""

import argparse
import csv
import gc
import json
import os
import pathlib
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
from tokenizers import Tokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Edit-distance backend (exact Levenshtein total distance) ───────────────────
try:
    import editdistance as _ed_mod

    def _edit_distance(a: str, b: str) -> int:
        return int(_ed_mod.eval(a, b))

    _ED_BACKEND = "editdistance"
except ImportError:
    try:
        from kaldialign import edit_distance as _ka_ed

        def _edit_distance(a: str, b: str) -> int:
            return int(_ka_ed(a, b)["total"])

        _ED_BACKEND = "kaldialign"
    except ImportError:

        def _edit_distance(a: str, b: str) -> int:
            if a == b:
                return 0
            la, lb = len(a), len(b)
            if la < lb:
                a, b, la, lb = b, a, lb, la
            if lb == 0:
                return la
            prev = list(range(lb + 1))
            for i, ca in enumerate(a, 1):
                cur = [i]
                for j, cb in enumerate(b, 1):
                    cost = 0 if ca == cb else 1
                    cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
                prev = cur
            return prev[-1]

        _ED_BACKEND = "pure_python"


# ── Constants & Verified Model Registry ────────────────────────────────────────
# Set per model folder when deployed so renamed Google Drive folders still resolve exact metadata & SPACE_ID
SCRIPT_DEFAULT_MODEL_KEY = "FDA_Hadith_Benchmark"

MODEL_METADATA = {
    "FDA_Hadith_Benchmark": ("FDA_Hadith", "Pure Hadith Specialist", 6),
    "FDA_Quran_Benchmark": ("FDA_Quran", "Pure Quran Specialist", 5),
    "FDA_Hadith_Quran_Benchmark": ("FDA_Hadith_Quran", "Hadith + Quran Bilingual Specialist", 6),
    "FDA_Tashkeela_Benchmark": ("FDA_Tashkeela", "Classical Arabic Generalist", 5),
    "FDA_Tashkeela_Hadith_Benchmark": ("FDA_Tashkeela_Hadith", "Tashkeela + Hadith Dual Specialist", 5),
    "FDA_Tashkeela_Hadith_Quran_Benchmark": ("FDA_Tashkeela_Hadith_Quran", "Trilingual Comprehensive Specialist", 5),
}

DATASETS_ORDER = [
    ("hadith_test", "Hadith (Test)", "hadith_test_gold.txt", "In-Domain / Test Split"),
    ("quran_test", "Quran (Test)", "quran_test_gold.txt", "In-Domain / Test Split"),
    ("tashkeela_test", "Tashkeela (Test)", "tashkeela_test_gold.txt", "In-Domain / Test Split"),
    ("hadith_quran_test", "Hadith + Quran (Test)", "hadith_quran_test_gold.txt", "Combined Test Split"),
    ("tashkeela_hadith_test", "Tashkeela + Hadith (Test)", "tashkeela_hadith_test_gold.txt", "Combined Test Split"),
    ("tashkeela_hadith_quran_test", "Tashkeela + Hadith + Quran (Test)", "tashkeela_hadith_quran_test_gold.txt", "Combined Test Split"),
    ("poetry_full", "Poetry / Ashaar (Whole)", "poetry_full_gold.txt", "Out-of-Domain Whole Corpus"),
    ("msa_full", "MSA (Whole)", "msa_full_gold.txt", "Out-of-Domain Whole Corpus"),
]

DIAC_CHARS = {"\u064E", "\u064F", "\u0650", "\u0652", "\u064B", "\u064C", "\u064D", "\u0651", "\u0670"}
ARABIC_LETTERS = set("ابتثجحخدذرزسشصضطظعغفقكلمنهويءآأؤإئىة")

# ── Self-Contained Exact CATT Scoring Tables ───────────────────────────────────
_BUCK2UNI = {
    "'": "\u0621", "|": "\u0622", ">": "\u0623", "&": "\u0624", "<": "\u0625",
    "}": "\u0626", "A": "\u0627", "b": "\u0628", "p": "\u0629", "t": "\u062A",
    "v": "\u062B", "j": "\u062C", "H": "\u062D", "x": "\u062E", "d": "\u062F",
    "*": "\u0630", "r": "\u0631", "z": "\u0632", "s": "\u0633", "$": "\u0634",
    "S": "\u0635", "D": "\u0636", "T": "\u0637", "Z": "\u0638", "E": "\u0639",
    "g": "\u063A", "_": "\u0640", "f": "\u0641", "q": "\u0642", "k": "\u0643",
    "l": "\u0644", "m": "\u0645", "n": "\u0646", "h": "\u0647", "w": "\u0648",
    "Y": "\u0649", "y": "\u064A", "F": "\u064B", "N": "\u064C", "K": "\u064D",
    "a": "\u064E", "u": "\u064F", "i": "\u0650", "~": "\u0651", "o": "\u0652",
    "`": "\u0670", "{": "\u0671",
}
_UNI2BUCK = {v: k for k, v in _BUCK2UNI.items()}
_UNI2BUCK["\ufefb"] = "lA"
_UNI2BUCK["\ufef7"] = "l>"
_UNI2BUCK["\ufef5"] = "l|"
_UNI2BUCK["\ufef9"] = "l<"
_AR2BW_TRANS = str.maketrans(_UNI2BUCK)

_INVERSE_TAGS = {
    "~a": "<SF>", "~u": "<SD>", "~i": "<SK>",
    "~F": "<SFF>", "~N": "<SDD>", "~K": "<SKK>",
}
_TAGS = {v: k for k, v in _INVERSE_TAGS.items()}
_TASHKEEL_SET = {
    "<PAD>", "<BOS>", "<EOS>", "<NT>", "<SD>", "<SDD>", "<SF>", "<SFF>",
    "<SK>", "<SKK>", "F", "K", "N", "a", "i", "o", "u", "~",
}
_SHADDAH_PAIRS = [("a~", "~a"), ("u~", "~u"), ("i~", "~i"), ("F~", "~F"), ("N~", "~N"), ("K~", "~K")]
_TAHKEEL_CHARS = ["F", "N", "K", "a", "u", "i", "~", "o"]
_CLEAN_RE = re.compile("[^\u0621-\u063A\u0640-\u0652\u0670\u0671\ufefb\ufef7\ufef5\ufef9 ]", flags=re.UNICODE)
_TAG_TO_CHR = {
    t: chr(0xE000 + i)
    for i, t in enumerate([
        "<PAD>", "<BOS>", "<EOS>", "<NT>", "<SD>", "<SDD>", "<SF>", "<SFF>",
        "<SK>", "<SKK>", "F", "K", "N", "a", "i", "o", "u", "~",
    ])
}


def catt_clean_text(text: str) -> str:
    """Exact CATT clean_text normalization."""
    text = text.replace("\u0640", "").replace("ٱ", "ا")
    return " ".join(_CLEAN_RE.sub(" ", text).split())


def decompose_word(word: str) -> List[Tuple[str, str]]:
    """Decompose an Arabic word into (base_char, sorted_diacritics) tuples."""
    items: List[Tuple[str, str]] = []
    curr_char = None
    curr_diacs: List[str] = []
    for ch in word:
        if ch in DIAC_CHARS:
            curr_diacs.append(ch)
        else:
            if curr_char is not None:
                items.append((curr_char, "".join(sorted(curr_diacs, reverse=True))))
            curr_char = ch
            curr_diacs = []
    if curr_char is not None:
        items.append((curr_char, "".join(sorted(curr_diacs, reverse=True))))
    return items


def _fast_split_tashkeel(cleaned_text: str) -> List[Tuple[str, str]]:
    bw = cleaned_text.translate(_AR2BW_TRANS).replace("`", "")
    for old, new in _SHADDAH_PAIRS:
        if old in bw:
            bw = bw.replace(old, new)
    for tc in _TAHKEEL_CHARS:
        dbl = tc * 2
        if dbl in bw:
            bw = bw.replace(dbl, tc)

    pairs: List[Tuple[str, str]] = [("<BOS>", "<BOS>")]
    n = len(bw)
    tset = _TASHKEEL_SET
    inv = _INVERSE_TAGS
    for i in range(n):
        c = bw[i]
        if c in tset:
            continue
        if i < n - 1 and bw[i + 1] in tset:
            nxt = bw[i + 1]
            if nxt == "~":
                if i + 2 < n:
                    tag = inv.get("~" + bw[i + 2])
                    if tag is not None:
                        pairs.append((c, tag))
                        continue
                pairs.append((c, "~"))
            else:
                pairs.append((c, nxt))
        else:
            pairs.append((c, "<NT>"))
    pairs.append(("<EOS>", "<EOS>"))
    return pairs


def _fast_combine(letters: List[str], tashkeels: List[str]) -> str:
    out: List[str] = []
    tags = _TAGS
    for l, t in zip(letters, tashkeels):
        out.append(l)
        if t in tags:
            out.append(tags[t])
        elif t != "<NT>":
            out.append(t)
    return "".join(out)


def _word_ed(s1: str, s2: str) -> Tuple[int, int]:
    w1 = s1.split()
    if s1 == s2:
        return 0, len(w1)
    w2 = s2.split()
    vocab: Dict[str, int] = {}
    c1 = "".join(chr(vocab.setdefault(w, len(vocab))) for w in w1)
    c2 = "".join(chr(vocab.setdefault(w, len(vocab))) for w in w2)
    return _edit_distance(c1, c2), len(w1)


def score_sentence_pair(ref: str, hyp: str) -> Tuple[int, ...]:
    """Return 12-int tuple: (der_ce_d, der_ce_l, wer_ce_d, wer_ce_l, der_nce_d, der_nce_l, wer_nce_d, wer_nce_l, ok_c, tot_c, g_ar_diac, g_ar_let)."""
    rc = catt_clean_text(ref)
    hc = catt_clean_text(hyp)
    rp = _fast_split_tashkeel(rc)
    hp = _fast_split_tashkeel(hc)

    r_letters = [a for a, _ in rp]
    r_ce = [b for _, b in rp]
    h_letters = [a for a, _ in hp]
    h_ce = [b for _, b in hp]

    r_nce = ["<NT>" if (i + 1 < len(rp) and rp[i + 1] == (" ", "<NT>")) else b for i, (_, b) in enumerate(rp)]
    h_nce = ["<NT>" if (i + 1 < len(hp) and hp[i + 1] == (" ", "<NT>")) else b for i, (_, b) in enumerate(hp)]

    tmap = _TAG_TO_CHR
    r_ce_s = "".join(tmap[x] for x in r_ce)
    h_ce_s = "".join(tmap[x] for x in h_ce)
    der_ce_d = 0 if r_ce_s == h_ce_s else _edit_distance(r_ce_s, h_ce_s)

    r_nce_s = "".join(tmap[x] for x in r_nce)
    h_nce_s = "".join(tmap[x] for x in h_nce)
    der_nce_d = 0 if r_nce_s == h_nce_s else _edit_distance(r_nce_s, h_nce_s)

    wer_ce_d, wer_ce_l = _word_ed(_fast_combine(r_letters, r_ce), _fast_combine(h_letters, h_ce))
    wer_nce_d, wer_nce_l = _word_ed(_fast_combine(r_letters, r_nce), _fast_combine(h_letters, h_nce))

    tot_c, ok_c = 0, 0
    gw, pw = rc.split(), hc.split()
    for g1, p1 in zip(gw[:min(len(gw), len(pw))], pw[:min(len(gw), len(pw))]):
        gd, pd = decompose_word(g1), decompose_word(p1)
        if gd and pd and gd[-1][0] == pd[-1][0]:
            tot_c += 1
            if gd[-1][1] == pd[-1][1]:
                ok_c += 1

    # Also measure gold diacritization coverage density
    g_ar_let, g_ar_diac = 0, 0
    has_diac_prev = False
    for ch in ref:
        if ch in DIAC_CHARS:
            if not has_diac_prev and g_ar_let > 0:
                g_ar_diac += 1
                has_diac_prev = True
        elif ch in ARABIC_LETTERS:
            g_ar_let += 1
            has_diac_prev = False
        else:
            has_diac_prev = False

    return (
        der_ce_d, len(r_ce), wer_ce_d, wer_ce_l,
        der_nce_d, len(r_nce), wer_nce_d, wer_nce_l,
        ok_c, tot_c, g_ar_diac, g_ar_let,
    )


def summarize_totals(totals: List[int], num_sentences: int, elapsed_sec: float) -> Dict[str, object]:
    """Compute final percentages from exact 12-int integer accumulators."""
    (
        der_ce_d, der_ce_l, wer_ce_d, wer_ce_l,
        der_nce_d, der_nce_l, wer_nce_d, wer_nce_l,
        ok_c, tot_c, g_ar_diac, g_ar_let,
    ) = totals
    der = (der_ce_d / max(1, der_ce_l)) * 100.0
    wer = (wer_ce_d / max(1, wer_ce_l)) * 100.0
    der_nc = (der_nce_d / max(1, der_nce_l)) * 100.0
    wer_nc = (wer_nce_d / max(1, wer_nce_l)) * 100.0
    char_acc = max(0.0, 100.0 - der)
    case_acc = (ok_c / max(1, tot_c)) * 100.0
    gold_cov = (g_ar_diac / max(1, g_ar_let)) * 100.0
    return {
        "char_diac_acc": round(char_acc, 2),
        "case_ending_acc": round(case_acc, 2),
        "der": round(der, 2),
        "wer": round(wer, 2),
        "der_nc": round(der_nc, 2),
        "wer_nc": round(wer_nc, 2),
        "total_characters": int(der_ce_l),
        "total_words": int(wer_ce_l),
        "num_sentences": int(num_sentences),
        "gold_letter_diacritic_coverage_pct": round(gold_cov, 2),
        "elapsed_seconds": round(elapsed_sec, 2),
        "raw_counts": {
            "der_ce_dist": int(der_ce_d), "der_ce_len": int(der_ce_l),
            "wer_ce_dist": int(wer_ce_d), "wer_ce_len": int(wer_ce_l),
            "der_nce_dist": int(der_nce_d), "der_nce_len": int(der_nce_l),
            "wer_nce_dist": int(wer_nce_d), "wer_nce_len": int(wer_nce_l),
            "case_ok": int(ok_c), "case_total": int(tot_c),
            "gold_diac_letters": int(g_ar_diac), "gold_ar_letters": int(g_ar_let),
        },
    }


# ── Model Loading & Batched Clause-Safe Inference ──────────────────────────────
def detect_space_id(project_dir: pathlib.Path, default_space_id: int, override_space_id: Optional[int]) -> Tuple[int, str]:
    if override_space_id is not None:
        return override_space_id, "cli_override"
    val_path = project_dir / "tokenizer" / "val_encoded.jsonl"
    if val_path.is_file():
        counts = {5: 0, 6: 0}
        with open(val_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= 50:
                    break
                rec = json.loads(line)
                for tid, td in zip(rec["token_ids"], rec["token_diacs"]):
                    if tid in (5, 6) and len(td) == 1 and td[0] == tid:
                        counts[tid] += 1
        if counts[5] > 0 or counts[6] > 0:
            detected = max(counts, key=counts.get)
            if detected != default_space_id:
                raise RuntimeError(
                    f"Verified SPACE_ID mismatch in {project_dir.name}: "
                    f"val_encoded.jsonl has {detected}, expected {default_space_id}"
                )
            return detected, "verified_val_encoded.jsonl"
    return default_space_id, "verified_model_registry"


def load_model_bundle(project_dir: pathlib.Path, device: torch.device, checkpoint_rel: str, override_space_id: Optional[int]):
    folder_name = project_dir.name
    lookup_key = folder_name if folder_name in MODEL_METADATA else SCRIPT_DEFAULT_MODEL_KEY
    if lookup_key in MODEL_METADATA:
        model_short, model_role, default_space_id = MODEL_METADATA[lookup_key]
    else:
        model_short = folder_name
        model_role = "ArabicWordBERT FDA Model"
        default_space_id = 5

    for k in list(sys.modules.keys()):
        if k == "src" or k.startswith("src."):
            del sys.modules[k]
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))

    from src.models.wordbert import ArabicWordBERTForPretraining

    meta = json.loads((project_dir / "tokenizer" / "tokenizer_metadata.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(project_dir / "tokenizer" / "unified_tokenizer_bpe.json"))

    ckpt_path = project_dir / checkpoint_rel
    if not ckpt_path.is_file():
        alt = project_dir / "checkpoints" / "checkpoint_phase3_best.pt"
        if alt.is_file():
            ckpt_path = alt
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")

    model = ArabicWordBERTForPretraining(
        vocab_size=meta["vocab_size"],
        diac_classes=meta["diac_classes"],
        diac_id_min=meta.get("diac_id_min", 7),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    space_id, space_src = detect_space_id(project_dir, default_space_id, override_space_id)
    vocab = tok.get_vocab()
    cls_id = vocab.get("[CLS]", 2)
    sep_id = vocab.get("[SEP]", 3)
    unk_id = vocab.get("[UNK]", 1)

    info = {
        "model_folder": folder_name,
        "model_short": model_short,
        "model_role": model_role,
        "checkpoint": str(ckpt_path.relative_to(project_dir)),
        "checkpoint_step": ckpt.get("step"),
        "best_val_loss": float(ckpt["best_val_loss"]) if ckpt.get("best_val_loss") is not None else None,
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "vocab_size": int(meta["vocab_size"]),
        "diac_classes": int(meta["diac_classes"]),
        "diac_id_min": int(meta.get("diac_id_min", 7)),
        "none_diac_id": int(meta.get("none_diac_id", 7)),
        "space_id": int(space_id),
        "space_id_source": space_src,
        "cls_id": int(cls_id),
        "sep_id": int(sep_id),
        "unk_id": int(unk_id),
    }
    del ckpt
    gc.collect()
    return model, tok, meta, info


def _get_word_encoding(w: str, tok: Tokenizer, unk_id: int, enc_cache: Dict[str, List[Tuple[int, str, int, int, bool]]]):
    cached = enc_cache.get(w)
    if cached is not None:
        return cached
    enc = tok.encode(w)
    items = [
        (tid, piece, st, en, (tid == unk_id) or (piece == "[UNK]"))
        for tid, piece, (st, en) in zip(enc.ids, enc.tokens, enc.offsets)
    ]
    if len(enc_cache) > 100_000:
        enc_cache.clear()
    enc_cache[w] = items
    return items


def split_into_clauses(
    text: str,
    tok: Tokenizer,
    unk_id: int,
    enc_cache: Dict[str, List[Tuple[int, str, int, int, bool]]],
    max_tokens: int = 470,
) -> List[Tuple[str, List[str], List[list]]]:
    words = text.strip().split()
    if not words:
        return [("", [], [])]
    word_encs = [_get_word_encoding(w, tok, unk_id, enc_cache) for w in words]
    total_tokens = 2 + sum(len(we) for we in word_encs) + max(0, len(words) - 1)
    if total_tokens <= max_tokens:
        return [(" ".join(words), words, word_encs)]

    clauses: List[Tuple[str, List[str], List[list]]] = []
    curr_w: List[str] = []
    curr_e: List[list] = []
    cnt = 2
    for w, we in zip(words, word_encs):
        wl = len(we) + 1
        if curr_w and cnt + wl > max_tokens:
            clauses.append((" ".join(curr_w), curr_w, curr_e))
            curr_w = [w]
            curr_e = [we]
            cnt = 2 + wl
        else:
            curr_w.append(w)
            curr_e.append(we)
            cnt += wl
            if cnt >= 280 and any(w.endswith(p) for p in (".", "،", "؛", "!", "؟", ":")):
                clauses.append((" ".join(curr_w), curr_w, curr_e))
                curr_w = []
                curr_e = []
                cnt = 2
    if curr_w:
        clauses.append((" ".join(curr_w), curr_w, curr_e))
    return clauses


def clean_diac_str(diac_id_to_str: Dict[int, str], rid: int) -> str:
    dm = diac_id_to_str.get(rid, "")
    return "" if dm in ("none", "∅", "<none>") else dm


def run_batch(
    model,
    seqs_ids: List[List[int]],
    seqs_diacs: List[List[List[int]]],
    device: torch.device,
    use_fp16: bool = False,
    max_slots: int = 16,
) -> List[List[List[int]]]:
    bsz = len(seqs_ids)
    max_len = max(len(s) for s in seqs_ids)
    t_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    t_diacs = torch.zeros((bsz, max_len, max_slots), dtype=torch.long)
    attn = torch.zeros((bsz, max_len), dtype=torch.bool)
    for b in range(bsz):
        seq_l = len(seqs_ids[b])
        t_ids[b, :seq_l] = torch.tensor(seqs_ids[b], dtype=torch.long)
        attn[b, :seq_l] = True
        for pos in range(seq_l):
            d = seqs_diacs[b][pos][:max_slots]
            if d:
                t_diacs[b, pos, :len(d)] = torch.tensor(d, dtype=torch.long)

    t_ids = t_ids.to(device, non_blocking=True)
    t_diacs = t_diacs.to(device, non_blocking=True)
    attn = attn.to(device, non_blocking=True)

    with torch.inference_mode():
        if use_fp16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(token_ids=t_ids, token_diacs=t_diacs, attention_mask=attn)
        else:
            out = model(token_ids=t_ids, token_diacs=t_diacs, attention_mask=attn)
        return out["diac_logits"].argmax(dim=-1).cpu().tolist()


def predict_sentences(
    model,
    tok: Tokenizer,
    meta: dict,
    info: dict,
    raw_sentences: List[str],
    device: torch.device,
    max_batch_size: int,
    max_batch_tokens: int,
    use_fp16: bool = False,
    enc_cache: Optional[Dict[str, list]] = None,
) -> List[str]:
    diac_id_to_str = {int(k): v for k, v in meta["diac_id_to_str"].items()}
    none_id = info["none_diac_id"]
    diac_id_min = info["diac_id_min"]
    space_id = info["space_id"]
    cls_id = info["cls_id"]
    sep_id = info["sep_id"]
    unk_id = info["unk_id"]
    if enc_cache is None:
        enc_cache = {}

    clauses: List[Tuple[str, List[str], List[list]]] = []
    sent_ranges: List[Tuple[int, int]] = []
    for s in raw_sentences:
        sc = split_into_clauses(s, tok, unk_id, enc_cache, max_tokens=470)
        st = len(clauses)
        clauses.extend(sc)
        sent_ranges.append((st, len(clauses)))

    clause_specs = []
    for c_idx, (_, words, word_encs) in enumerate(clauses):
        tids = [cls_id]
        sdiacs = [[cls_id]]
        wmap = []
        for wi, (w, we) in enumerate(zip(words, word_encs)):
            for tid, piece, st, en, is_unk in we:
                tids.append(tid)
                sdiacs.append([none_id] * (1 if is_unk else len(piece)))
                wmap.append((wi, w[st:en], is_unk, piece))
            if wi < len(words) - 1:
                tids.append(space_id)
                sdiacs.append([space_id])
                wmap.append((-1, " ", False, " "))
        tids.append(sep_id)
        sdiacs.append([sep_id])
        clause_specs.append((c_idx, len(tids), len(words), tids, sdiacs, wmap))

    # Length-sort clauses to minimize padding waste and memory spikes
    clause_specs.sort(key=lambda x: x[1])
    pred_clauses = [""] * len(clauses)

    idx = 0
    n_clauses = len(clause_specs)
    while idx < n_clauses:
        batch = []
        max_l = 0
        while idx < n_clauses and len(batch) < max_batch_size:
            cand = clause_specs[idx]
            cand_max = max(max_l, cand[1])
            if batch and cand_max * (len(batch) + 1) > max_batch_tokens:
                break
            batch.append(cand)
            max_l = cand_max
            idx += 1

        b_preds = run_batch(model, [x[3] for x in batch], [x[4] for x in batch], device=device, use_fp16=use_fp16)
        for b, (c_idx, _, n_words, _, _, wmap) in enumerate(batch):
            res_words: List[List[str]] = [[] for _ in range(n_words)]
            ti = 1
            for wi, orig_slice, is_unk, piece in wmap:
                if wi == -1:
                    ti += 1
                    continue
                if is_unk:
                    res_words[wi].append(orig_slice)
                else:
                    pch = []
                    for ci, ch in enumerate(piece):
                        rid = diac_id_min + b_preds[b][ti][min(ci, 15)]
                        pch.append(ch + clean_diac_str(diac_id_to_str, rid))
                    res_words[wi].append("".join(pch))
                ti += 1
            pred_clauses[c_idx] = " ".join("".join(pw) for pw in res_words)

    return [" ".join(pred_clauses[st:en]) for st, en in sent_ranges]


# ── Dataset Resolution, Resumable Chunked Runner & Output Writers ──────────────
def resolve_dataset_path(project_dir: pathlib.Path, filename: str) -> pathlib.Path:
    candidates = [
        project_dir / "evaluation_datasets" / filename,
        project_dir.parent / "evaluation_datasets" / filename,
        pathlib.Path("/content/drive/MyDrive/evaluation_datasets") / filename,
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Evaluation dataset '{filename}' not found in {project_dir / 'evaluation_datasets'}. "
        "Upload the 'evaluation_datasets' folder into your project directory first."
    )


def strip_diacritics(line: str) -> str:
    return "".join(c for c in line if c not in DIAC_CHARS)


def load_gold_lines(path: pathlib.Path, max_samples: Optional[int]) -> List[str]:
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_samples and max_samples > 0:
        lines = lines[:max_samples]
    return lines


def load_base_cache(cache_path: pathlib.Path) -> Dict[str, Tuple[int, ...]]:
    cache: Dict[str, Tuple[int, ...]] = {}
    if not cache_path.is_file():
        return cache
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            cache[rec["gold"]] = tuple(rec["counts"])
    return cache


def append_base_cache(cache_path: pathlib.Path, entries: List[Tuple[str, Tuple[int, ...]]]) -> None:
    if not entries:
        return
    with open(cache_path, "a", encoding="utf-8") as f:
        for gold_line, counts in entries:
            f.write(json.dumps({"gold": gold_line, "counts": list(counts)}, ensure_ascii=False) + "\n")


def evaluate_one_dataset(
    ds_key: str,
    ds_label: str,
    ds_category: str,
    gold_path: pathlib.Path,
    model,
    tok: Tokenizer,
    meta: dict,
    info: dict,
    device: torch.device,
    progress_dir: pathlib.Path,
    base_cache: Dict[str, Tuple[int, ...]],
    base_cache_path: pathlib.Path,
    cache_eligible: bool,
    chunk_size: int,
    max_batch_size: int,
    max_batch_tokens: int,
    use_fp16: bool,
    max_samples: Optional[int],
    samples_out: dict,
) -> Dict[str, object]:
    gold_lines = load_gold_lines(gold_path, max_samples=max_samples)
    total_n = len(gold_lines)
    prog_file = progress_dir / f"{ds_key}_progress.json"

    start_idx = 0
    totals = [0] * 12
    prev_elapsed = 0.0

    if prog_file.is_file():
        saved = json.loads(prog_file.read_text(encoding="utf-8"))
        cur_is_full = not bool(max_samples and max_samples > 0)
        if saved.get("total_n") == total_n and saved.get("is_full", True) == cur_is_full:
            start_idx = int(saved.get("completed_n", 0))
            totals = [int(x) for x in saved["totals"]]
            prev_elapsed = float(saved.get("elapsed_seconds", 0.0))
            if saved.get("samples"):
                samples_out[ds_key] = saved["samples"]

    if start_idx >= total_n:
        res = summarize_totals(totals, total_n, prev_elapsed)
        res["dataset_key"] = ds_key
        res["dataset_label"] = ds_label
        res["category"] = ds_category
        res["file"] = gold_path.name
        per_ds_dir = progress_dir.parent / "per_dataset"
        per_ds_dir.mkdir(parents=True, exist_ok=True)
        (per_ds_dir / f"{info['model_short']}_{ds_key}.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"  [CACHED DONE] {ds_label:<34} | {total_n:>7,} sents | "
            f"CharAcc={res['char_diac_acc']:6.2f}% | CaseAcc={res['case_ending_acc']:6.2f}% | "
            f"DER={res['der']:5.2f}% | WER={res['wer']:5.2f}%",
            flush=True,
        )
        return res

    if start_idx > 0:
        print(f"  [RESUME] {ds_label} from line {start_idx:,}/{total_n:,}...", flush=True)
    else:
        print(f"  [RUN] {ds_label:<34} ({total_n:,} lines)...", flush=True)

    t0 = time.time()
    new_cache_entries: List[Tuple[str, Tuple[int, ...]]] = []

    for c_start in range(start_idx, total_n, chunk_size):
        chunk_gold = gold_lines[c_start : min(c_start + chunk_size, total_n)]
        uncached_idx = []
        uncached_raw = []
        chunk_counts: List[Optional[Tuple[int, ...]]] = [None] * len(chunk_gold)

        for i, g_line in enumerate(chunk_gold):
            if g_line in base_cache:
                chunk_counts[i] = base_cache[g_line]
            else:
                uncached_idx.append(i)
                uncached_raw.append(strip_diacritics(g_line))

        pred_samples_map: Dict[int, str] = {}
        if uncached_raw:
            preds = predict_sentences(
                model=model,
                tok=tok,
                meta=meta,
                info=info,
                raw_sentences=uncached_raw,
                device=device,
                max_batch_size=max_batch_size,
                max_batch_tokens=max_batch_tokens,
                use_fp16=use_fp16,
            )
            for local_pos, pred_line in zip(uncached_idx, preds):
                g_line = chunk_gold[local_pos]
                sc = score_sentence_pair(g_line, pred_line)
                chunk_counts[local_pos] = sc
                if local_pos < 3 and c_start == 0:
                    pred_samples_map[local_pos] = pred_line
                if cache_eligible and g_line not in base_cache:
                    base_cache[g_line] = sc
                    new_cache_entries.append((g_line, sc))

        for sc in chunk_counts:
            for k in range(12):
                totals[k] += sc[k]

        if c_start == 0 and ds_key not in samples_out:
            samples_out[ds_key] = [
                {
                    "gold": chunk_gold[i],
                    "pred": pred_samples_map.get(i, "(served from base test cache)"),
                }
                for i in range(min(3, len(chunk_gold)))
            ]

        if cache_eligible and new_cache_entries:
            append_base_cache(base_cache_path, new_cache_entries)
            new_cache_entries.clear()

        done_n = c_start + len(chunk_gold)
        cur_elapsed = prev_elapsed + (time.time() - t0)
        prog_payload = {
            "dataset_key": ds_key,
            "is_full": not bool(max_samples and max_samples > 0),
            "total_n": total_n,
            "completed_n": done_n,
            "totals": totals,
            "elapsed_seconds": cur_elapsed,
            "samples": samples_out.get(ds_key, []),
        }
        tmp_prog = progress_dir / f"{ds_key}_progress.tmp"
        tmp_prog.write_text(json.dumps(prog_payload, ensure_ascii=False), encoding="utf-8")
        tmp_prog.replace(prog_file)

        cur_metrics = summarize_totals(totals, done_n, cur_elapsed)
        rate_s = done_n / max(0.1, cur_elapsed) if start_idx == 0 else (done_n - start_idx) / max(0.1, time.time() - t0)
        eta_s = (total_n - done_n) / max(0.01, rate_s)
        print(
            f"    chunk {done_n:>7,}/{total_n:,} ({100.0 * done_n / total_n:5.1f}%) | "
            f"CharAcc={cur_metrics['char_diac_acc']:6.2f}% DER={cur_metrics['der']:5.2f}% WER={cur_metrics['wer']:5.2f}% | "
            f"ETA ~{eta_s/60:4.1f}m",
            flush=True,
        )

    final_elapsed = prev_elapsed + (time.time() - t0)
    res = summarize_totals(totals, total_n, final_elapsed)
    res["dataset_key"] = ds_key
    res["dataset_label"] = ds_label
    res["category"] = ds_category
    res["file"] = gold_path.name

    # Save completed final_summary into progress file & per-dataset file for cross-cell aggregation
    prog_payload = json.loads(prog_file.read_text(encoding="utf-8"))
    prog_payload["final_summary"] = res
    tmp_prog = progress_dir / f"{ds_key}_progress.tmp"
    tmp_prog.write_text(json.dumps(prog_payload, ensure_ascii=False), encoding="utf-8")
    tmp_prog.replace(prog_file)

    per_ds_dir = progress_dir.parent / "per_dataset"
    per_ds_dir.mkdir(parents=True, exist_ok=True)
    (per_ds_dir / f"{info['model_short']}_{ds_key}.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"  [DONE] {ds_label:<34} | {total_n:>7,} sents ({res['total_words']:>10,} w) | "
        f"CharAcc={res['char_diac_acc']:6.2f}% | CaseAcc={res['case_ending_acc']:6.2f}% | "
        f"DER={res['der']:5.2f}% | WER={res['wer']:5.2f}% | DER-NC={res['der_nc']:5.2f}% | WER-NC={res['wer_nc']:5.2f}% "
        f"({final_elapsed:.1f}s)",
        flush=True,
    )
    return res


def collect_completed_results(
    progress_dir: pathlib.Path,
    just_ran_results: List[Dict[str, object]],
    just_ran_samples: dict,
    is_full_run: bool,
) -> Tuple[List[Dict[str, object]], dict]:
    """Merge newly evaluated datasets with any previously completed datasets in evaluation_results/progress/."""
    merged_map: Dict[str, Dict[str, object]] = {r["dataset_key"]: r for r in just_ran_results}
    merged_samples: dict = dict(just_ran_samples)

    for ds_key, _, _, _ in DATASETS_ORDER:
        pf = progress_dir / f"{ds_key}_progress.json"
        if not pf.is_file():
            continue
        saved = json.loads(pf.read_text(encoding="utf-8"))
        if saved.get("is_full", True) != is_full_run:
            continue
        if int(saved.get("completed_n", 0)) >= int(saved.get("total_n", 1)):
            if ds_key not in merged_map and isinstance(saved.get("final_summary"), dict):
                merged_map[ds_key] = saved["final_summary"]
            if ds_key not in merged_samples and saved.get("samples"):
                merged_samples[ds_key] = saved["samples"]

    ordered_results = [merged_map[k] for k, _, _, _ in DATASETS_ORDER if k in merged_map]
    ordered_samples = {k: merged_samples[k] for k, _, _, _ in DATASETS_ORDER if k in merged_samples}
    return ordered_results, ordered_samples


def save_final_outputs(
    out_dir: pathlib.Path,
    info: dict,
    results: List[Dict[str, object]],
    device_desc: str,
    samples_out: dict,
) -> Tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    short = info["model_short"]
    json_path = out_dir / f"{short}_full_evaluation_results.json"
    csv_path = out_dir / f"{short}_full_evaluation_results.csv"
    md_path = out_dir / f"{short}_full_evaluation_report.md"
    samples_path = out_dir / f"{short}_full_evaluation_samples.txt"

    macro_all = {
        k: round(sum(r[k] for r in results) / len(results), 2)
        for k in ("char_diac_acc", "case_ending_acc", "der", "wer", "der_nc", "wer_nc")
    }
    test_only = [r for r in results if "Test Split" in r["category"]]
    macro_test = (
        {
            k: round(sum(r[k] for r in test_only) / len(test_only), 2)
            for k in ("char_diac_acc", "case_ending_acc", "der", "wer", "der_nc", "wer_nc")
        }
        if test_only
        else {}
    )

    payload = {
        "model": info,
        "device": device_desc,
        "edit_distance_backend": _ED_BACKEND,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
        "macro_average_all_datasets": macro_all,
        "macro_average_6_test_splits": macro_test,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_fields = [
        "model_short", "model_folder", "dataset_key", "dataset_label", "category",
        "num_sentences", "total_words", "total_characters", "gold_letter_diacritic_coverage_pct",
        "char_diac_acc", "case_ending_acc", "der", "wer", "der_nc", "wer_nc", "elapsed_seconds",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in results:
            row = {k: r.get(k, "") for k in csv_fields}
            row["model_short"] = short
            row["model_folder"] = info["model_folder"]
            w.writerow(row)

    lines = [
        f"# {short} — Full Dataset Evaluation Report",
        "",
        f"- **Model Folder:** `{info['model_folder']}` ({info['model_role']})",
        f"- **Checkpoint:** `{info['checkpoint']}` (step `{info['checkpoint_step']}`, best val loss `{info['best_val_loss']}`)",
        f"- **Verified `[SPACE]` Token ID:** `{info['space_id']}` ({info['space_id_source']})",
        f"- **Hardware / Precision:** `{device_desc}` | Backend: `{_ED_BACKEND}`",
        "",
        "| Dataset | Category | Sentences | Words | Gold Diac % | Char Diac Acc | Case Ending Acc | DER | WER | DER-NC | WER-NC | Time (s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['dataset_label']} | {r['category']} | {r['num_sentences']:,} | {r['total_words']:,} | "
            f"{r['gold_letter_diacritic_coverage_pct']:.2f}% | **{r['char_diac_acc']:.2f}%** | "
            f"{r['case_ending_acc']:.2f}% | {r['der']:.2f}% | {r['wer']:.2f}% | "
            f"{r['der_nc']:.2f}% | {r['wer_nc']:.2f}% | {r['elapsed_seconds']:.1f} |"
        )
    if macro_test:
        lines.append(
            f"| **Macro Average (6 Test Splits)** | Summary | — | — | — | **{macro_test['char_diac_acc']:.2f}%** | "
            f"**{macro_test['case_ending_acc']:.2f}%** | **{macro_test['der']:.2f}%** | **{macro_test['wer']:.2f}%** | "
            f"**{macro_test['der_nc']:.2f}%** | **{macro_test['wer_nc']:.2f}%** | — |"
        )
    lines.append(
        f"| **Macro Average (All {len(results)} Datasets)** | Summary | — | — | — | **{macro_all['char_diac_acc']:.2f}%** | "
        f"**{macro_all['case_ending_acc']:.2f}%** | **{macro_all['der']:.2f}%** | **{macro_all['wer']:.2f}%** | "
        f"**{macro_all['der_nc']:.2f}%** | **{macro_all['wer_nc']:.2f}%** | — |"
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    s_lines = [f"Sample predictions for {short} ({info['checkpoint']}):", ""]
    for ds_key, ex_list in samples_out.items():
        s_lines.append(f"=== {ds_key} ===")
        for idx, ex in enumerate(ex_list, 1):
            s_lines.append(f"  [{idx}] GOLD: {ex['gold'][:300]}")
            s_lines.append(f"  [{idx}] PRED: {ex['pred'][:300]}")
        s_lines.append("")
    samples_path.write_text("\n".join(s_lines), encoding="utf-8")

    return json_path, csv_path, md_path


def main():
    parser = argparse.ArgumentParser(description="Evaluate ArabicWordBERT FDA model on full test splits + whole OOD datasets.")
    parser.add_argument("--project_dir", type=str, default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 AMP autocast on CUDA (default: FP32 for exact parity)")
    parser.add_argument("--batch_size", type=int, default=0, help="Max batch size (0 = auto: 96 CUDA / 16 CPU)")
    parser.add_argument("--max_batch_tokens", type=int, default=0, help="Max padded tokens per batch (0 = auto: 8192 CUDA / 2048 CPU)")
    parser.add_argument("--chunk_size", type=int, default=2000, help="Sentences per checkpoint chunk (default: 2000)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads when running on CPU")
    parser.add_argument("--max_samples", type=int, default=0, help="Optional cap per dataset (0 = FULL datasets)")
    parser.add_argument("--datasets", type=str, nargs="*", default=None, help="Optional subset of dataset keys")
    parser.add_argument("--space_id", type=int, default=None, help="Optional override for [SPACE] token ID")
    parser.add_argument("--force", action="store_true", help="Ignore saved checkpoints and re-run from scratch")
    args = parser.parse_args()

    project_dir = pathlib.Path(args.project_dir).resolve()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cpu":
        torch.set_num_threads(max(1, args.threads))
        max_batch_size = args.batch_size or 16
        max_batch_tokens = args.max_batch_tokens or 2048
        device_desc = f"CPU (threads={max(1, args.threads)}, FP32)"
    else:
        gpu_name = torch.cuda.get_device_name(0)
        max_batch_size = args.batch_size or 96
        max_batch_tokens = args.max_batch_tokens or 8192
        prec = "FP16" if args.fp16 else "FP32"
        device_desc = f"CUDA GPU ({gpu_name}, {prec})"

    out_dir = project_dir / "evaluation_results"
    progress_dir = out_dir / "progress"
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_dir.mkdir(parents=True, exist_ok=True)

    selected_keys = set(args.datasets) if args.datasets else {d[0] for d in DATASETS_ORDER}
    base_cache_path = progress_dir / "base_test_line_cache.jsonl"

    if args.force:
        for k in selected_keys:
            pf = progress_dir / f"{k}_progress.json"
            if pf.is_file():
                pf.unlink()
        if {"hadith_test", "quran_test", "tashkeela_test"} & selected_keys and base_cache_path.is_file():
            base_cache_path.unlink()

    print("=" * 88, flush=True)
    print(f"  FULL-DATASET EVALUATION: {project_dir.name}", flush=True)
    print(f"  Device         : {device_desc} | ED Backend: {_ED_BACKEND}", flush=True)
    print(f"  Batch Limits   : max_batch_size={max_batch_size}, max_batch_tokens={max_batch_tokens}, chunk_size={args.chunk_size}", flush=True)
    print("=" * 88, flush=True)

    model, tok, meta, info = load_model_bundle(project_dir, device, args.checkpoint, args.space_id)
    print(
        f"  Loaded model   : {info['model_short']} | ckpt={info['checkpoint']} "
        f"(step={info['checkpoint_step']}, best_val_loss={info['best_val_loss']})",
        flush=True,
    )
    print(
        f"  Tokenizer IDs  : vocab={info['vocab_size']:,}, classes={info['diac_classes']}, "
        f"space_id={info['space_id']} ({info['space_id_source']})",
        flush=True,
    )

    base_cache = load_base_cache(base_cache_path)
    results = []
    samples_out: dict = {}
    t_all = time.time()

    for ds_key, ds_label, fname, ds_cat in DATASETS_ORDER:
        if ds_key not in selected_keys:
            continue
        gold_path = resolve_dataset_path(project_dir, fname)
        cache_eligible = ds_key in ("hadith_test", "quran_test", "tashkeela_test") and not (args.max_samples and args.max_samples > 0)
        res = evaluate_one_dataset(
            ds_key=ds_key,
            ds_label=ds_label,
            ds_category=ds_cat,
            gold_path=gold_path,
            model=model,
            tok=tok,
            meta=meta,
            info=info,
            device=device,
            progress_dir=progress_dir,
            base_cache=base_cache,
            base_cache_path=base_cache_path,
            cache_eligible=cache_eligible,
            chunk_size=args.chunk_size,
            max_batch_size=max_batch_size,
            max_batch_tokens=max_batch_tokens,
            use_fp16=args.fp16,
            max_samples=args.max_samples if args.max_samples > 0 else None,
            samples_out=samples_out,
        )
        results.append(res)

    merged_results, merged_samples = collect_completed_results(
        progress_dir=progress_dir,
        just_ran_results=results,
        just_ran_samples=samples_out,
        is_full_run=not bool(args.max_samples and args.max_samples > 0),
    )
    json_p, csv_p, md_p = save_final_outputs(out_dir, info, merged_results, device_desc, merged_samples)
    print("=" * 88, flush=True)
    print(f"  RUN COMPLETE in {(time.time() - t_all)/60:.2f} min | Combined datasets saved: {len(merged_results)}/8", flush=True)
    print(f"  JSON   : {json_p}", flush=True)
    print(f"  CSV    : {csv_p}", flush=True)
    print(f"  Report : {md_p}", flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
