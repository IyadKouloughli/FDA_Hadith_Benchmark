# In-Context Arabic Grammar-Aware Benchmark Evaluation Report
## ArabicWordBERT FDA Models (Stage 3 Best Checkpoints)

> **Contextual Evaluation Note:** This evaluation preserves full sentential grammatical context. Diacritics of each word depend directly on preceding and surrounding words in the sentence, enabling the model to accurately capture Arabic grammar, syntactic governance (*عوامل النحو والإعراب*), and case endings.

### Executive Summary Table (Macro-Averages across all 5 Domains)

| Model Name | Domain Focus | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | Pure Hadith Specialist | **70.14%** | **49.85%** | 29.86% | 68.72% | 22.61% | 57.62% |
| **Hadith_Quran** | Hadith + Quran Bilingual Specialist | **72.45%** | **50.29%** | 27.55% | 66.31% | 21.22% | 55.91% |
| **Quran** | Quran Specialist | **61.79%** | **30.33%** | 38.21% | 105.92% | 30.57% | 91.51% |
| **Tashkeela** | Classical Arabic Generalist | **80.08%** | **70.46%** | 19.92% | 52.30% | 15.50% | 43.79% |

---

### Domain-Specific Performance Breakdowns

#### Domain: Hadith Benchmark

| Model | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **91.50%** | **85.35%** | 8.50% | 22.11% | 5.64% | 15.09% |
| **Hadith_Quran** | **91.48%** | **84.59%** | 8.52% | 23.97% | 5.45% | 15.80% |
| **Quran** | **57.78%** | **7.29%** | 42.22% | 131.82% | 33.01% | 110.20% |
| **Tashkeela** | **91.82%** | **87.88%** | 8.18% | 21.61% | 5.75% | 16.35% |

#### Domain: Quran Benchmark

| Model | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **73.46%** | **58.84%** | 26.54% | 64.14% | 19.77% | 51.77% |
| **Hadith_Quran** | **80.65%** | **71.21%** | 19.35% | 51.52% | 14.61% | 41.67% |
| **Quran** | **84.42%** | **79.80%** | 15.58% | 39.90% | 12.12% | 34.09% |
| **Tashkeela** | **82.95%** | **71.97%** | 17.05% | 50.76% | 12.58% | 38.89% |

#### Domain: Tashkeela (Classical)

| Model | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **69.48%** | **41.05%** | 30.52% | 76.16% | 21.97% | 62.10% |
| **Hadith_Quran** | **69.71%** | **28.55%** | 30.29% | 79.57% | 22.35% | 64.86% |
| **Quran** | **58.51%** | **16.29%** | 41.49% | 131.74% | 33.18% | 110.87% |
| **Tashkeela** | **93.56%** | **90.36%** | 6.44% | 19.93% | 4.63% | 14.42% |

#### Domain: MSA (Modern Standard)

| Model | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **63.32%** | **28.48%** | 36.68% | 83.65% | 27.91% | 73.17% |
| **Hadith_Quran** | **64.92%** | **24.11%** | 35.08% | 80.63% | 27.13% | 69.63% |
| **Quran** | **56.20%** | **8.61%** | 43.80% | 129.47% | 35.28% | 110.66% |
| **Tashkeela** | **69.22%** | **54.17%** | 30.78% | 73.31% | 24.15% | 65.84% |

#### Domain: Ashaar (Poetry)

| Model | Char Diac Acc (%) | Case (I'rab) Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **52.93%** | **35.54%** | 47.07% | 97.52% | 37.74% | 85.95% |
| **Hadith_Quran** | **55.49%** | **42.98%** | 44.51% | 95.87% | 36.54% | 87.60% |
| **Quran** | **52.03%** | **39.67%** | 47.97% | 96.69% | 39.25% | 91.74% |
| **Tashkeela** | **62.86%** | **47.93%** | 37.14% | 95.87% | 30.38% | 83.47% |

---
### Methodology & Metric Definitions
1. **Full-Sentence In-Context Conditioning:** Text is diacritized without artificial clause slicing. Each word conditions on the full bidirectional sentence context and surrounding vocalized diacritics.
2. **Character Diacritics Accuracy (%):** Exact match percentage calculated via Levenshtein edit distance ($100.0 - \text{DER}$). Standardized in CATT (Comprehensive Arabic Tashkeel Toolkit).
3. **Case-Ending (I'rab) Accuracy (%):** Accuracy on the final grammatical diacritic mark of each word based on syntactic alignment.
4. **DER / WER:** Diacritic Error Rate and Word Error Rate with full case endings.
5. **DER-NC / WER-NC:** Diacritic Error Rate and Word Error Rate ignoring the last grammatical letter (internal morphology only).