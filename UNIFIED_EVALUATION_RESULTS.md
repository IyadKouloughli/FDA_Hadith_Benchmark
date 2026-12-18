# Unified Benchmark Evaluation Results: FDA_Hadith_Benchmark

- **Model Folder**: `FDA_Hadith_Benchmark`
- **Checkpoint Evaluated**: Stage 3 Best Model (`checkpoints/best_model.pt`)
- **Evaluation Benchmark Suite**: Unified Cross-Domain Standard (100 sentences per domain)
- **Metric Standards**: CATT / ACL Levenshtein Alignment (`kaldialign`) + Word-Decomposed Case Analysis

---

## 1. Summary of Benchmark Metrics

| Evaluation Benchmark Domain | Sentences | Char Diac Acc (%) | Case Ending Acc (%) | DER (with CE) (%) | WER (with CE) (%) | DER (without CE) (%) | WER (without CE) (%) |
|:----------------------------|:---------:|:-----------------:|:-------------------:|:-----------------:|:-----------------:|:--------------------:|:--------------------:|
| Hadith Benchmark            | 150       |            93.77% |              91.27% |             6.23% |            16.18% |                4.56% |               12.72% |
| Quran Benchmark             | 150       |            74.75% |              62.33% |            25.25% |            62.49% |               19.26% |               51.33% |
| Tashkeela (Classical)       | 150       |            73.82% |              50.43% |            26.18% |            65.95% |               19.26% |               55.94% |
| MSA (Modern Standard)       | 150       |            63.44% |              30.39% |            36.56% |            86.91% |               28.12% |               77.07% |
| Ashaar (Poetry)             | 150       |            53.70% |              31.13% |            46.30% |            98.68% |               35.73% |               85.65% |
| **Macro Average (All Domains)**| **750** | **         71.89%** | **           53.11%** | **         28.11%** | **         66.04%** | **            21.39%** | **            56.54%** |

---

## 2. Metric Calculation Standards

1. **Character Diacritics Accuracy (%)**: `100.0 - DER(with CE)`, reflecting exact Levenshtein character vocalization accuracy.
2. **Case Ending Accuracy (%)**: Syntactic I'rab accuracy strictly evaluated on word-final letters across aligned words.
3. **DER (Diacritic Error Rate with Case Ending, %)**: Levenshtein edit distance on full diacritic sequence (CATT / ACL standard).
4. **WER (Word Error Rate with Case Ending, %)**: Word-level edit distance where any diacritic mistake marks the word erroneous.
5. **DER-NC (without Case Ending, %)**: Diacritic error rate excluding word-final case endings.
6. **WER-NC (without Case Ending, %)**: Word error rate excluding word-final case endings.
