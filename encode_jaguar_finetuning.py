"""Encode Jaguar one-record-per-line text into FDA JSONL for LoRA fine-tuning."""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

import src.core.config as C
from prepare_data import decompose_word


def build_index_file(path: str) -> None:
    offsets = []
    with open(path, "rb") as handle:
        offset = 0
        for line in handle:
            offsets.append(offset)
            offset += len(line)
    with open(path + ".idx", "wb") as handle:
        handle.write(b"".join(offset.to_bytes(8, "little") for offset in offsets))


def encode_split(
    tokenizer: Tokenizer,
    diac_map: dict[str, int],
    none_id: int,
    source_path: Path,
    output_path: Path,
) -> int:
    count = 0
    with source_path.open("r", encoding="utf-8") as source, output_path.open(
        "w", encoding="utf-8"
    ) as output:
        for line in source:
            text = line.strip()
            if not text:
                continue
            words = text.split()
            token_ids = [C.CLS_ID]
            token_diacs = [[C.CLS_ID]]
            word_ids = [-1]

            for word_index, word in enumerate(words):
                surface_word, diac_chars = decompose_word(word)
                if not surface_word:
                    continue
                encoded = tokenizer.encode(surface_word)
                char_offset = 0
                for token_id, piece in zip(encoded.ids, encoded.tokens):
                    piece_length = len(piece)
                    piece_diacs = diac_chars[
                        char_offset:char_offset + piece_length
                    ]
                    char_offset += piece_length
                    slot_ids = [
                        diac_map.get(diac, none_id) for diac in piece_diacs
                    ][:C.MAX_DIACS_PER_TOKEN]
                    token_ids.append(token_id)
                    token_diacs.append(slot_ids or [none_id])
                    word_ids.append(word_index)

                if word_index < len(words) - 1:
                    token_ids.append(C.SPACE_ID)
                    token_diacs.append([C.SPACE_ID])
                    word_ids.append(-1)

            token_ids.append(C.SEP_ID)
            token_diacs.append([C.SEP_ID])
            word_ids.append(-1)

            if len(token_ids) > C.MAX_LENGTH:
                token_ids = token_ids[:C.MAX_LENGTH]
                token_diacs = token_diacs[:C.MAX_LENGTH]
                word_ids = word_ids[:C.MAX_LENGTH]
                token_ids[-1] = C.SEP_ID
                token_diacs[-1] = [C.SEP_ID]
                word_ids[-1] = -1

            output.write(
                json.dumps(
                    {
                        "token_ids": token_ids,
                        "token_diacs": token_diacs,
                        "word_ids": word_ids,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data_preprocessed/jaguar")
    parser.add_argument("--output-dir", default="tokenizer/jaguar_finetuning")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    input_dir = (project_dir / args.input_dir).resolve()
    output_dir = (project_dir / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    C.sync_with_tokenizer()
    tokenizer_path = project_dir / "tokenizer" / "unified_tokenizer_bpe.json"
    metadata_path = project_dir / "tokenizer" / "tokenizer_metadata.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    diac_map = {
        symbol: int(metadata["diac_id_min"]) + index
        for index, symbol in enumerate(metadata["diac_symbols"])
    }
    counts = {}
    for split in ("train", "val", "test"):
        source = input_dir / f"{split}.txt"
        output = output_dir / f"{split}_encoded.jsonl"
        counts[split] = encode_split(
            tokenizer,
            diac_map,
            int(metadata["none_diac_id"]),
            source,
            output,
        )
        build_index_file(str(output))
        print(f"{split}: {counts[split]:,} -> {output}")

    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "source_dir": str(input_dir),
                "records": counts,
                "tokenizer": str(tokenizer_path),
                "metadata": str(metadata_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
