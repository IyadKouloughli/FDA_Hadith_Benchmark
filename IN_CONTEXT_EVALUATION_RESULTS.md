# In-Context Arabic Grammar-Aware Benchmark Evaluation Report
## ArabicWordBERT FDA Models (Stage 3 Best Checkpoints)

> **Contextual Evaluation Note:** This evaluation preserves full sentential grammatical context. Diacritics of each word depend directly on preceding and surrounding words in the sentence, enabling the model to accurately capture Arabic grammar, syntactic governance (*عوامل النحو والإعراب*), and case endings.

### Executive Summary Table (Macro-Averages across all 5 Domains)

| Model Name | Domain Focus | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | Pure Hadith Specialist | **70.14%** | **49.85%** | 29.86% | 68.72% | 22.61% | 57.62% |

---

### Domain-Specific Performance Breakdowns

#### Domain: Hadith Benchmark

| Model | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **91.50%** | **85.35%** | 8.50% | 22.11% | 5.64% | 15.09% |

#### Domain: Quran Benchmark

| Model | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **73.46%** | **58.84%** | 26.54% | 64.14% | 19.77% | 51.77% |

#### Domain: Tashkeela (Classical)

| Model | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **69.48%** | **41.05%** | 30.52% | 76.16% | 21.97% | 62.10% |

#### Domain: MSA (Modern Standard)

| Model | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **63.32%** | **28.48%** | 36.68% | 83.65% | 27.91% | 73.17% |

#### Domain: Ashaar (Poetry)

| Model | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **52.93%** | **35.54%** | 47.07% | 97.52% | 37.74% | 85.95% |

---
### Methodology & Metric Definitions
1. **Full-Sentence In-Context Conditioning:** Text is diacritized without artificial clause slicing. Each word conditions on the full bidirectional sentence context and surrounding vocalized diacritics.
2. **Character Diacritics Accuracy (%):** Exact match percentage calculated via Levenshtein edit distance ($100.0 - \text{DER}$). Standardized in CATT (Comprehensive Arabic Tashkeel Toolkit).
3. **Case-Ending (I'rab) Accuracy (%):** Accuracy on the final grammatical diacritic mark of each word based on syntactic alignment.
4. **DER / WER:** Diacritic Error Rate and Word Error Rate with full case endings.
5. **DER-NC / WER-NC:** Diacritic Error Rate and Word Error Rate ignoring the last grammatical letter (internal morphology only).