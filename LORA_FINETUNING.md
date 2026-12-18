# LoRA Fine-tuning

The repository includes a custom LoRA implementation for the FDA-MLM
attention and feed-forward `nn.Linear` modules. It does not require
Hugging Face PEFT; checkpoint/module-name assumptions are kept local to
this architecture.

## Required local files

Place the base checkpoint outside Git or in `checkpoints/` (which is
ignored):

```text
checkpoints/best_model.pt
tokenizer/unified_tokenizer_bpe.json
tokenizer/tokenizer_metadata.json
```

The base checkpoint and tokenizer must come from the same FDA-Hadith
training run. Do not mix a checkpoint from one benchmark with another
benchmark tokenizer.

## Encode Jaguar

```powershell
python encode_jaguar_finetuning.py
```

This writes encoded JSONL and byte-offset indexes under
`tokenizer/jaguar_finetuning/`. Encoded and adapter `.pt` files are
ignored by Git.

## Start LoRA training

```powershell
python train.py `
  --train_jsonl tokenizer/jaguar_finetuning/train_encoded.jsonl `
  --val_jsonl tokenizer/jaguar_finetuning/val_encoded.jsonl `
  --checkpoint_dir checkpoints/lora_run `
  --base_checkpoint checkpoints/best_model.pt `
  --lora_rank 8 `
  --lora_alpha 16 `
  --lora_dropout 0.05 `
  --lr 0.00003 `
  --batch_size 2 `
  --grad_accum 8 `
  --total_steps 6000 `
  --eval_steps 100 `
  --from_scratch
```

The T4 starting configuration should be selected conservatively:

- effective batch: 16 if VRAM permits, otherwise 8–16 through accumulation;
- rank: 8;
- alpha: 16;
- LoRA dropout: 0.05;
- learning rate: `3e-5` or `5e-5` initially; `1e-4` is an experiment, not the safest default;
- 2–5 epochs represented by steps and dataset length;
- AMP depends on the repository/runtime and should be tested before a long run.

Use a fixed, non-overlapping held-out set for final selection. Random
Jaguar splits can contain close Hadith duplicates or variants.

## What is trained

- LoRA parameters in attention and FF `Linear` modules.
- the diacritic prediction head.
- Surface MLM head remains frozen by the LoRA setup.

The adapter is written to:

```text
checkpoints/lora_run/lora_adapter.pt
```

It contains:

- LoRA metadata;
- base-checkpoint path;
- trainable LoRA and diacritic-head state.

## Quality gates

Select checkpoints using held-out character DER/WER, case-ending accuracy,
word accuracy, and manual review. Loss alone is not sufficient.

