"""Inference script for ArabicWordBERT FDA-MLM.

Takes undiacritized Arabic text and outputs the text diacritized by the model.
Uses dynamic diacritic mapping table from tokenizer metadata, verified per-model
[SPACE] ID detection, offset-based [UNK] span preservation, and clause splitting
above 470 BPE tokens.
"""

import argparse
import json
import os
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from tokenizers import Tokenizer as HFTokenizer

from src.core import config as C
from src.models.wordbert import ArabicWordBERTForPretraining

_MODEL_DEFAULT_SPACE_ID: Dict[str, int] = {
    "FDA_Hadith_Benchmark": 6,
    "FDA_Hadith_Quran_Benchmark": 6,
    "FDA_Quran_Benchmark": 5,
    "FDA_Tashkeela_Benchmark": 5,
    "FDA_Tashkeela_Hadith_Benchmark": 5,
    "FDA_Tashkeela_Hadith_Quran_Benchmark": 5,
}

_model: Optional[ArabicWordBERTForPretraining] = None
_tokenizer: Optional[HFTokenizer] = None
_detected_space_id: Optional[int] = None


def detect_space_id(project_dir: Optional[str] = None, tokenizer_path: Optional[str] = None) -> int:
    """Detect the true training-encoded [SPACE] token ID from val_encoded.jsonl or model registry."""
    if project_dir is None:
        if tokenizer_path:
            p = pathlib.Path(tokenizer_path).resolve()
            cand_dir = p.parent.parent if p.parent.name == "tokenizer" else p.parent
        else:
            cand_dir = pathlib.Path(C.BASE_DIR)
    else:
        cand_dir = pathlib.Path(project_dir)

    val_path = cand_dir / "tokenizer" / "val_encoded.jsonl"
    if val_path.is_file():
        counts = {5: 0, 6: 0}
        try:
            with open(val_path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if idx >= 50:
                        break
                    rec = json.loads(line)
                    for tid, td in zip(rec.get("token_ids", []), rec.get("token_diacs", [])):
                        if tid in (5, 6) and len(td) == 1 and td[0] == tid:
                            counts[tid] += 1
            if counts[5] > 0 or counts[6] > 0:
                return max(counts, key=counts.get)
        except Exception:
            pass

    if cand_dir.name in _MODEL_DEFAULT_SPACE_ID:
        return _MODEL_DEFAULT_SPACE_ID[cand_dir.name]
    return C.SPACE_ID


def load_fda_model(
    checkpoint_path: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    device: str = "cpu",
) -> Tuple[ArabicWordBERTForPretraining, HFTokenizer]:
    """Load model and tokenizer lazily."""
    global _model, _tokenizer, _detected_space_id

    C.sync_with_tokenizer(
        os.path.join(os.path.dirname(tokenizer_path), "tokenizer_metadata.json")
        if tokenizer_path and os.path.basename(tokenizer_path).endswith(".json") and "metadata" not in os.path.basename(tokenizer_path)
        else tokenizer_path
    )

    if _model is None:
        tok_path = tokenizer_path or C.UNIFIED_TOKENIZER_PATH
        if not os.path.exists(tok_path):
            raise FileNotFoundError(f"Tokenizer not found at: {tok_path}")
        _tokenizer = HFTokenizer.from_file(tok_path)
        _detected_space_id = detect_space_id(tokenizer_path=tok_path)

        ckpt_path = checkpoint_path or C.CKPT_BEST
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Model checkpoint not found at: {ckpt_path}")
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location=device)

        _model = ArabicWordBERTForPretraining(
            vocab_size=C.VOCAB_SIZE,
            diac_classes=C.DIAC_CLASSES,
            diac_id_min=C.DIAC_ID_MIN,
        )
        _model.load_state_dict(ckpt["model"])
        _model.to(device).eval()

    return _model, _tokenizer


def _get_specials(tok: HFTokenizer, space_id: Optional[int] = None) -> Tuple[int, int, int, int]:
    vocab = tok.get_vocab()
    cls_id = int(vocab.get("[CLS]", C.CLS_ID))
    sep_id = int(vocab.get("[SEP]", C.SEP_ID))
    unk_id = int(vocab.get("[UNK]", C.UNK_ID))
    sp_id = int(space_id if space_id is not None else (_detected_space_id if _detected_space_id is not None else detect_space_id()))
    return cls_id, sep_id, unk_id, sp_id


def _split_into_clauses(
    text: str,
    tok: HFTokenizer,
    unk_id: int,
    max_tokens: int = 470,
) -> List[Tuple[List[str], List[List[Tuple[int, str, int, int, bool]]]]]:
    words = text.strip().split()
    if not words:
        return [([], [])]

    word_encs: List[List[Tuple[int, str, int, int, bool]]] = []
    for w in words:
        enc = tok.encode(w)
        items = [
            (tid, piece, st, en, (tid == unk_id) or (piece == "[UNK]"))
            for tid, piece, (st, en) in zip(enc.ids, enc.tokens, enc.offsets)
        ]
        word_encs.append(items)

    total_tokens = 2 + sum(len(we) for we in word_encs) + max(0, len(words) - 1)
    if total_tokens <= max_tokens:
        return [(words, word_encs)]

    clauses: List[Tuple[List[str], List[List[Tuple[int, str, int, int, bool]]]]] = []
    curr_w: List[str] = []
    curr_e: List[List[Tuple[int, str, int, int, bool]]] = []
    cnt = 2
    for w, we in zip(words, word_encs):
        wl = len(we) + 1
        if curr_w and cnt + wl > max_tokens:
            clauses.append((curr_w, curr_e))
            curr_w = [w]
            curr_e = [we]
            cnt = 2 + wl
        else:
            curr_w.append(w)
            curr_e.append(we)
            cnt += wl
            if cnt >= 280 and any(w.endswith(p) for p in (".", "،", "؛", "!", "؟", ":")):
                clauses.append((curr_w, curr_e))
                curr_w = []
                curr_e = []
                cnt = 2
    if curr_w:
        clauses.append((curr_w, curr_e))
    return clauses


def diacritize_batch(
    texts: List[str],
    batch_size: int = 32,
    checkpoint_path: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    device: str = "cpu",
    show_progress: bool = False,
    model: Optional[ArabicWordBERTForPretraining] = None,
    tokenizer: Optional[HFTokenizer] = None,
    space_id: Optional[int] = None,
) -> List[str]:
    """Takes a list of undiacritized Arabic texts and returns diacritized texts using batched GPU/CPU inference."""
    if model is None or tokenizer is None:
        model, tok = load_fda_model(checkpoint_path, tokenizer_path, device)
    else:
        tok = tokenizer
    none_id = getattr(C, "NONE_DIAC_ID", 7)
    max_slots = C.MAX_DIACS_PER_TOKEN
    diac_map = C.DIAC_ID_TO_STR
    diac_min = C.DIAC_ID_MIN
    cls_id, sep_id, unk_id, sp_id = _get_specials(tok, space_id=space_id)

    clauses: List[Tuple[List[str], List[List[Tuple[int, str, int, int, bool]]]]] = []
    sent_ranges: List[Tuple[int, int]] = []
    for text in texts:
        sc = _split_into_clauses(text, tok, unk_id=unk_id, max_tokens=min(470, C.MAX_LENGTH - 10))
        st = len(clauses)
        clauses.extend(sc)
        sent_ranges.append((st, len(clauses)))

    pred_clauses: List[str] = [""] * len(clauses)
    total = len(clauses)
    range_iter = range(0, total, batch_size)
    if show_progress:
        try:
            from tqdm import tqdm
            range_iter = tqdm(range_iter, desc="Diacritizing Batches", total=(total + batch_size - 1) // batch_size)
        except ImportError:
            pass

    for i in range_iter:
        batch_clauses = clauses[i : i + batch_size]
        batch_seqs = []
        batch_diacs = []
        batch_mappings = []
        batch_words_list = []

        for words, word_encs in batch_clauses:
            batch_words_list.append(words)
            if not words:
                batch_seqs.append([cls_id, sep_id])
                batch_diacs.append([[cls_id], [sep_id]])
                batch_mappings.append([])
                continue

            t_ids = [cls_id]
            t_diacs = [[cls_id]]
            w_map = []

            for w_idx, (w, we) in enumerate(zip(words, word_encs)):
                for tid, piece, st, en, is_unk in we:
                    t_ids.append(tid)
                    t_diacs.append([none_id] * (1 if is_unk else len(piece)))
                    w_map.append((w_idx, w[st:en], is_unk, piece))
                if w_idx < len(words) - 1:
                    t_ids.append(sp_id)
                    t_diacs.append([sp_id])
                    w_map.append((-1, " ", False, " "))

            t_ids.append(sep_id)
            t_diacs.append([sep_id])

            batch_seqs.append(t_ids)
            batch_diacs.append(t_diacs)
            batch_mappings.append(w_map)

        max_len = max(len(seq) for seq in batch_seqs)
        B = len(batch_clauses)

        tensor_ids = torch.full((B, max_len), C.PAD_ID, dtype=torch.long, device=device)
        tensor_diacs = torch.full((B, max_len, max_slots), C.PAD_ID, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.bool, device=device)

        for b_idx in range(B):
            seq = batch_seqs[b_idx]
            L = len(seq)
            tensor_ids[b_idx, :L] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[b_idx, :L] = True

            d_seq = batch_diacs[b_idx]
            for pos in range(L):
                slots = d_seq[pos][:max_slots]
                if slots:
                    tensor_diacs[b_idx, pos, :len(slots)] = torch.tensor(slots, dtype=torch.long, device=device)

        with torch.no_grad():
            outputs = model(token_ids=tensor_ids, token_diacs=tensor_diacs, attention_mask=attn_mask)
            diac_logits = outputs["diac_logits"]
            if diac_logits.dim() == 4:
                batch_pred_slots = diac_logits.argmax(dim=-1).cpu().tolist()
            else:
                pred_raw = diac_logits.argmax(dim=-1).cpu().tolist()
                batch_pred_slots = [[[x] * max_slots for x in seq] for seq in pred_raw]

        for b_idx in range(B):
            words = batch_words_list[b_idx]
            if not words:
                pred_clauses[i + b_idx] = ""
                continue

            w_map = batch_mappings[b_idx]
            pred_slots = batch_pred_slots[b_idx]
            result_words: List[List[str]] = [[] for _ in range(len(words))]
            tok_idx = 1  # Skip CLS

            for w_idx, orig_slice, is_unk, piece in w_map:
                if w_idx == -1:
                    tok_idx += 1
                    continue
                if tok_idx >= len(pred_slots):
                    result_words[w_idx].append(orig_slice)
                    tok_idx += 1
                    continue
                if is_unk:
                    result_words[w_idx].append(orig_slice)
                else:
                    piece_chars = []
                    for char_idx, char in enumerate(piece):
                        slot_idx = min(char_idx, max_slots - 1)
                        raw_diac_id = diac_min + pred_slots[tok_idx][slot_idx]
                        diac_mark = diac_map.get(raw_diac_id, "")
                        if diac_mark in ("none", "∅", "<none>") or raw_diac_id == none_id:
                            diac_mark = ""
                        piece_chars.append(char + diac_mark)
                    result_words[w_idx].append("".join(piece_chars))
                tok_idx += 1

            pred_clauses[i + b_idx] = " ".join("".join(pw) for pw in result_words)

    return [" ".join(c for c in pred_clauses[st:en] if c) for st, en in sent_ranges]


def diacritize(
    text: str,
    checkpoint_path: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    device: str = "cpu",
    model: Optional[ArabicWordBERTForPretraining] = None,
    tokenizer: Optional[HFTokenizer] = None,
    space_id: Optional[int] = None,
) -> str:
    """Takes undiacritized Arabic text and returns diacritized text using FDA-MLM."""
    res = diacritize_batch(
        [text],
        batch_size=1,
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
        device=device,
        model=model,
        tokenizer=tokenizer,
        space_id=space_id,
    )
    return res[0] if res else ""


def main():
    parser = argparse.ArgumentParser(description="ArabicWordBERT FDA-MLM Text Diacritization")
    parser.add_argument("--text", type=str, default=None, help="Text to diacritize")
    parser.add_argument("--interactive", action="store_true", help="Interactive prompt mode")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    if args.interactive:
        print("Loading ArabicWordBERT FDA-MLM model...")
        load_fda_model(args.checkpoint, args.tokenizer, device)
        print("Ready! Enter Arabic text to diacritize (type 'exit' or 'quit' to quit):\n")
        while True:
            try:
                line = input("Arabic > ").strip()
                if line.lower() in ("exit", "quit", "q"):
                    break
                if not line:
                    continue
                out = diacritize(line, args.checkpoint, args.tokenizer, device)
                print(f"Diac   > {out}\n")
            except (KeyboardInterrupt, EOFError):
                break
    elif args.text:
        out = diacritize(args.text, args.checkpoint, args.tokenizer, device)
        print(out)
    else:
        sample = "كتب الطالب الدرس في المدرسة"
        print(f"Sample input : {sample}")
        try:
            out = diacritize(sample, args.checkpoint, args.tokenizer, device)
            print(f"Diacritized  : {out}")
        except FileNotFoundError as exc:
            print(f"Notice: Model checkpoint not yet found ({exc}). Train model before testing inference.")


if __name__ == "__main__":
    main()
