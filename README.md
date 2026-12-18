# ArabicWordBERT FDA-MLM: Pure Hadith Benchmark (30,000 Steps)
## Direct Fair Comparison Benchmark with `FDA_Tashkeela_Benchmark` and `FDA_Hadith_Quran_Benchmark`

This repository implements **ArabicWordBERT** trained on the pure **Hadith Corpus** under the **EXACT SAME experimental configuration** as [`FDA_Tashkeela_Benchmark`](../FDA_Tashkeela_Benchmark) and [`FDA_Hadith_Quran_Benchmark`](../FDA_Hadith_Quran_Benchmark):
- **30,000 Total Steps** (across the exact 3-phase curriculum)
- **Seed 42** (identical across data loaders, masking, and model initialization)
- **OUR Exact 7-Step Preprocessing Pipeline**
- **OUR Exact 32k Dynamic FDA BPE Tokenizer** (15 dynamic diacritic classes)
- **OUR Exact 6-Layer DeBERTa Architecture** with **Position-Aware Concat Projection Fusion** (~57M parameters)

---

## 1. 3-Way Experimental Control Matrix

| Experimental Dimension | `FDA_Hadith_Benchmark` (*This Folder*) | `FDA_Hadith_Quran_Benchmark` | `FDA_Tashkeela_Benchmark` | Control Status |
| :--- | :---: | :---: | :---: | :---: |
| **Training Corpus** | **Pure Hadith (26,990 lines)** | Hadith + Quran (31,980 lines) | Tashkeela (~1,700,000 lines) | **Isolated Variable (Corpus)** |
| **Total Training Steps** | **30,000 Steps** | **30,000 Steps** | **30,000 Steps** | **100% Identical** |
| **Random Seed** | **42** | **42** | **42** | **100% Identical** |
| **Effective Batch Size** | **128** (32 batch $\times$ 4 accum) | **128** (32 batch $\times$ 4 accum) | **128** (32 batch $\times$ 4 accum) | **100% Identical** |
| **Learning Rate & Warmup** | 1e-4, 1,000 warmup, Cosine Decay | 1e-4, 1,000 warmup, Cosine Decay | 1e-4, 1,000 warmup, Cosine Decay | **100% Identical** |
| **Evaluation Frequency** | Every 500 Steps | Every 500 Steps | Every 500 Steps | **100% Identical** |
| **Validation Patience** | Patience: 8, P2-Patience: 10 | Patience: 8, P2-Patience: 10 | Patience: 8, P2-Patience: 10 | **100% Identical** |
| **Preprocessing Pipeline** | **7-Step Arabic Pipeline** | **7-Step Arabic Pipeline** | **7-Step Arabic Pipeline** | **100% Identical** |
| **Tokenizer Architecture** | **32k BPE + 15 Dynamic Diacritics** | **32k BPE + 15 Dynamic Diacritics** | **32k BPE + 15 Dynamic Diacritics** | **100% Identical** |
| **Encoder Depth & Heads** | 6 Layers, 8 Attention Heads | 6 Layers, 8 Attention Heads | 6 Layers, 8 Attention Heads | **100% Identical** |
| **Hidden & FF Dimensions** | $d_{model}=512$, $d_{ff}=2048$ | $d_{model}=512$, $d_{ff}=2048$ | $d_{model}=512$, $d_{ff}=2048$ | **100% Identical** |
| **Embedding Fusion** | **Position-Aware Concat Proj** | **Position-Aware Concat Proj** | **Position-Aware Concat Proj** | **100% Identical** |
| **Curriculum Schedule** | 3-Phase ($30\% \to 5\% \to 30\% \to 5\% \to 30\%$) | 3-Phase ($30\% \to 5\% \to 30\% \to 5\% \to 30\%$) | 3-Phase ($30\% \to 5\% \to 30\% \to 5\% \to 30\%$) | **100% Identical** |

> **Scientific Purpose:**  
> By fixing all hyperparameters and training budgets, this 3-way benchmark directly isolates:
> 1. **Impact of Adding Quran:** Pure Hadith vs. Hadith + Quran.
> 2. **Impact of Data Scaling:** Pure Hadith (~27k sentences) vs. Tashkeela (~1.7M sentences).

---

## 2. 3-Phase Curriculum Schedule (30,000 Steps)

| Stage | Steps | Budget | Input / Masking Description | Loss Objective |
| :--- | :---: | :---: | :--- | :--- |
| **Phase 1 (Token MLM)** | 0 – 9,000 | 30% | 15% random subword & diacritic masking | $\frac{1}{2}(\mathcal{L}_{\text{surface}} + \mathcal{L}_{\text{diac}})$ |
| **Blend 1 $\to$ 2** | 9,000 – 10,500 | 5% | 50/50 blend between token and whole-word masking | $\frac{1}{2}(\mathcal{L}_{\text{surface}} + \mathcal{L}_{\text{diac}})$ |
| **Phase 2 (WWM)** | 10,500 – 19,500 | 30% | 15% Whole Word Masking (surface words + FDA diacritics) | $\frac{1}{2}(\mathcal{L}_{\text{surface}} + \mathcal{L}_{\text{diac}})$ |
| **Blend 2 $\to$ 3 (Annealing)** | 19,500 – 21,000 | 5% | Progressive ramp into 100% sequence diacritization | Diacritic Cross-Entropy |
| **Phase 3 (Full Sequence)** | 21,000 – 30,000 | 30% | **100% Unvocalized Text In $\to$ 100% Gold Diacritics Out** | Pure Diacritic Cross-Entropy |

---

## 3. Directory Structure

```text
FDA_Hadith_Benchmark/
├── ArabicWordBERT_Hadith_Train.ipynb       # Interactive Google Colab T4 master training notebook
├── train.py                                # CLI training runner (default seed 42, 30,000 steps)
├── evaluate.py                             # MLM accuracy, slot accuracy, and case-ending accuracy runner
├── evaluate_der_wer.py                     # Official Levenshtein DER/WER benchmark runner (kaldialign)
├── diacritize.py                           # CLI and interactive diacritization inference runner
├── prepare_data.py                         # 7-step preprocessing & FDA encoding runner
├── train_tokenizer.py                      # Dynamic dual-stream BPE tokenizer trainer
├── dry_run_audit.py                        # Full-system smoke test / validation script
├── data_preprocessed/                      # Cleaned Hadith splits
│   ├── train.txt                           # 26,990 sentences
│   ├── val.txt                             #  3,373 sentences
│   └── test.txt                            #  3,375 sentences
├── tokenizer/                              # Dynamic 32k Unified Tokenizer & encoded jsonl splits
│   ├── unified_tokenizer_bpe.json          # 32,000 BPE vocabulary + 15 dynamic diacritics
│   ├── tokenizer_metadata.json             # Dynamic diacritic mappings & metadata
│   ├── train_encoded.jsonl                 # 26,990 tokenized samples
│   ├── val_encoded.jsonl                   #  3,373 tokenized samples
│   └── test_encoded.jsonl                  #  3,375 tokenized samples
├── checkpoints/                            # Model checkpoints directory (ready for training)
├── eval_datasets/                          # Benchmark evaluation datasets
├── evaluation_outputs/                     # Saved prediction texts & score reports
└── src/
    ├── core/                               # config.py (TOTAL_STEPS=30000, SEED=42), constants.py
    ├── data/                               # dataset.py, preprocess.py
    ├── models/                             # DeBERTa encoder, Position-Aware Concat Proj, heads
    └── pipelines/                          # train.py, evaluate.py, diacritize.py
```

---

## 4. How to Run

### Smoke Test (Audit / Dry Run):
```bash
python dry_run_audit.py
```

### Full 35,000-Step Training (CLI):
```bash
python train.py --total_steps 35000 --seed 42 --batch_size 32 --grad_accum 4
```

### In-Domain Accuracy Evaluation:
```bash
python evaluate.py --checkpoint checkpoints/best_model.pt --eval_samples 2500
```

### Levenshtein DER & WER Evaluation:
```bash
python evaluate_der_wer.py --checkpoint checkpoints/best_model.pt --max_samples 1000
```
