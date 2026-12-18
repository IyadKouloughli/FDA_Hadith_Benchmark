# Checkpoint Summary

Large checkpoint binaries are intentionally not stored in this repository.

## Published FDA-Hadith model

- Model: FDA_Hadith_Benchmark
- Architecture: ArabicWordBERT FDA-MLM
- Best checkpoint: `checkpoints/best_model.pt`
- Final training step: 35,000
- Phase: `phase3`
- Training summary:
  - train loss: `0.58348`
  - validation loss: `0.60244`
  - validation full accuracy: `0.95818`
  - validation letter accuracy: `1.0`
  - validation diacritic accuracy: `0.95818`
- Reported held-out Hadith character accuracy: `98.75%`
- Reported held-out Hadith case-ending accuracy: `98.26%`
- Reported held-out Hadith DER: `1.25%`
- Reported held-out Hadith WER: `4.11%`

## Checkpoints excluded

The following 655 MB-class files should be downloaded or distributed through Git LFS/model releases rather than normal Git pushes:

- `checkpoints/best_model.pt`
- `checkpoints/checkpoint_phase1_best.pt`
- `checkpoints/checkpoint_phase2_best.pt`
- `checkpoints/checkpoint_phase3_best.pt`
- `checkpoints/latest_checkpoint.pt`

## Fine-tuning provenance

Use the matching FDA-Hadith tokenizer and metadata:

- `tokenizer/unified_tokenizer_bpe.json`
- `tokenizer/tokenizer_metadata.json`

Do not pair this checkpoint with another benchmark folder's tokenizer unless the checkpoint provenance and vocabulary IDs are verified.

