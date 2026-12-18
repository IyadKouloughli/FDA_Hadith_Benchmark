# Master Cross-Domain Benchmark Evaluation Report: 4 ArabicWordBERT FDA Models

- **Evaluation Benchmark Suite**: Standardized Cross-Domain Suite (100 sentences per domain across 5 domains)
- **Total Samples Evaluated**: 500 sentences per model (over 24,000 words & 117,000 character slots per model)
- **Alignment Engine**: Levenshtein Dynamic Alignment (CATT / ACL Standard)

---

## 1. Executive Summary Table (Macro-Averages Across All 5 Domains)

| Model Name / Architecture | Domain Focus | Overall Char Diac Acc (%) | Overall Case Ending Acc (%) | Overall DER (CE) (%) | Overall WER (CE) (%) | Overall DER-NC (%) | Overall WER-NC (%) |
|:--------------------------|:-------------|:-------------------------:|:---------------------------:|:--------------------:|:--------------------:|:------------------:|:------------------:|
| **Hadith** | Hadith Specialist | ** 71.89%** | ** 53.11%** | ** 28.11%** | ** 66.04%** | ** 21.39%** | ** 56.54%** |
| **Hadith_Quran** | Hadith + Quran Bilingual | ** 72.74%** | ** 51.50%** | ** 27.26%** | ** 67.22%** | ** 20.95%** | ** 57.02%** |
| **Quran** | Quran Specialist | ** 61.62%** | ** 30.57%** | ** 38.38%** | **106.32%** | ** 30.71%** | ** 91.90%** |
| **Tashkeela** | Tashkeela Classical Generalist | ** 81.30%** | ** 71.58%** | ** 18.70%** | ** 51.74%** | ** 14.48%** | ** 43.37%** |

---

## 2. Granular Cross-Domain Breakdown

### Benchmark Domain: Hadith Benchmark

| Model Architecture | Char Diac Acc (%) | Case Ending Acc (%) | DER (CE) (%) | WER (CE) (%) | DER-NC (%) | WER-NC (%) |
|:-------------------|:-----------------:|:-------------------:|:------------:|:------------:|:----------:|:----------:|
| Hadith             |           93.77% |             91.27% |       6.23% |      16.18% |     4.56% |    12.72% |
| Hadith_Quran       |           90.95% |             85.27% |       9.05% |      25.20% |     6.18% |    18.45% |
| Quran              |           57.19% |              6.92% |      42.81% |     129.91% |    33.36% |   108.84% |
| Tashkeela          |           89.26% |             84.91% |      10.74% |      26.90% |     7.77% |    21.92% |

### Benchmark Domain: Quran Benchmark

| Model Architecture | Char Diac Acc (%) | Case Ending Acc (%) | DER (CE) (%) | WER (CE) (%) | DER-NC (%) | WER-NC (%) |
|:-------------------|:-----------------:|:-------------------:|:------------:|:------------:|:----------:|:----------:|
| Hadith             |           74.75% |             62.33% |      25.25% |      62.49% |    19.26% |    51.33% |
| Hadith_Quran       |           80.35% |             71.38% |      19.65% |      54.00% |    14.90% |    43.49% |
| Quran              |           86.06% |             82.05% |      13.94% |      35.17% |    10.94% |    30.56% |
| Tashkeela          |           82.33% |             72.68% |      17.67% |      52.55% |    13.17% |    41.55% |

### Benchmark Domain: Tashkeela (Classical)

| Model Architecture | Char Diac Acc (%) | Case Ending Acc (%) | DER (CE) (%) | WER (CE) (%) | DER-NC (%) | WER-NC (%) |
|:-------------------|:-----------------:|:-------------------:|:------------:|:------------:|:----------:|:----------:|
| Hadith             |           73.82% |             50.43% |      26.18% |      65.95% |    19.26% |    55.94% |
| Hadith_Quran       |           71.86% |             31.61% |      28.14% |      73.63% |    20.36% |    58.46% |
| Quran              |           57.57% |             12.29% |      42.43% |     133.29% |    33.79% |   112.98% |
| Tashkeela          |           94.47% |             92.54% |       5.53% |      16.92% |     4.10% |    12.84% |

### Benchmark Domain: MSA (Modern Standard)

| Model Architecture | Char Diac Acc (%) | Case Ending Acc (%) | DER (CE) (%) | WER (CE) (%) | DER-NC (%) | WER-NC (%) |
|:-------------------|:-----------------:|:-------------------:|:------------:|:------------:|:----------:|:----------:|
| Hadith             |           63.44% |             30.39% |      36.56% |      86.91% |    28.12% |    77.07% |
| Hadith_Quran       |           63.84% |             25.97% |      36.16% |      88.10% |    28.18% |    76.41% |
| Quran              |           53.76% |              8.99% |      46.24% |     137.88% |    37.67% |   118.79% |
| Tashkeela          |           74.51% |             50.15% |      25.49% |      67.84% |    19.46% |    56.65% |

### Benchmark Domain: Ashaar (Poetry)

| Model Architecture | Char Diac Acc (%) | Case Ending Acc (%) | DER (CE) (%) | WER (CE) (%) | DER-NC (%) | WER-NC (%) |
|:-------------------|:-----------------:|:-------------------:|:------------:|:------------:|:----------:|:----------:|
| Hadith             |           53.70% |             31.13% |      46.30% |      98.68% |    35.73% |    85.65% |
| Hadith_Quran       |           56.71% |             43.27% |      43.29% |      95.14% |    35.14% |    88.30% |
| Quran              |           53.53% |             42.60% |      46.47% |      95.36% |    37.78% |    88.30% |
| Tashkeela          |           65.94% |             57.62% |      34.06% |      94.48% |    27.87% |    83.89% |

---

## 3. Dual-Stream Token/Slot MLM Accuracy (In-Context Gold Tokens Reference)

When evaluated directly on the token stream (`test_encoded.jsonl`) using the Stage 3 MLM diacritic head:

| Model Architecture | In-Domain Corpus | Diac Slot Accuracy (All) | Diac Slot-0 Accuracy | Case-Ending Accuracy | Token Diacritic Accuracy |
|:---|:---:|:---:|:---:|:---:|:---:|
| **FDA_Hadith_Benchmark** | Hadith Test Set | **99.11%** | **99.50%** | **98.89%** | **98.71%** |
| **FDA_Tashkeela_Benchmark** | Tashkeela Test Set | **98.01%** | **98.77%** | **97.55%** | **94.35%** |
