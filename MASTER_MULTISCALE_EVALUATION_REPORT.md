# Multi-Scale Comprehensive Benchmark Evaluation Report (HADITH)
## ArabicWordBERT Dual-Stream FDA Models: 10, 50, and 100 Evaluation Scales

This report presents the multi-scale evaluation across three operational configurations:
1. **Words WITH Context:** Sentences have full gold diacritics, target word diacritics are masked with `[MASK]`. The model predicts the word depending on sentential syntax.
2. **Words WITHOUT Context (CAMeL Tools Validation):** Words are evaluated in isolation without context, and predictions are verified against the **CAMeL Tools Morphological Lexicon** for linguistic legitimacy.
3. **Sentences WITH Context (Method B):** Complete unvocalized sentences diacritized via sequential contextual refinement (words condition on preceding words' diacritics).

---

### Scale: 10 Items Evaluation Summary

#### 1. Words WITH Context (Scale: 10 Words)
| Model Name | Exact Word Match Acc (%) | Char Diac Acc (%) | Case-Ending (I'rab) Acc (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: |
| **Hadith** | **100.00%** | 100.00% | 100.00% | 8.1s |
| **Hadith_Quran** | **100.00%** | 100.00% | 100.00% | 9.7s |
| **Quran** | **10.00%** | 52.63% | 22.22% | 11.4s |
| **Tashkeela** | **100.00%** | 100.00% | 100.00% | 7.5s |

#### 2. Words WITHOUT Context + CAMeL Tools Validation (Scale: 10 Words)
| Model Name | Gold Exact Match (%) | **CAMeL Morphological Validity (%)** | Char Diac Acc (%) | Case Acc (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | 20.00% | **40.00%** | 50.00% | 33.33% | 0.2s |
| **Hadith_Quran** | 0.00% | **40.00%** | 34.21% | 22.22% | 0.2s |
| **Quran** | 0.00% | **50.00%** | 39.47% | 11.11% | 0.2s |
| **Tashkeela** | 0.00% | **60.00%** | 52.63% | 0.00% | 0.2s |

#### 3. Sentences WITH Context (Method B - Scale: 10 Sentences)
| Model Name | Char Acc (%) | Case Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **92.20%** | **88.14%** | 7.80% | 20.16% | 5.48% | 14.82% |
| **Hadith_Quran** | **92.77%** | **88.14%** | 7.23% | 20.36% | 4.91% | 14.62% |
| **Quran** | **56.13%** | **9.72%** | 43.87% | 136.36% | 34.04% | 114.03% |
| **Tashkeela** | **91.35%** | **89.13%** | 8.65% | 20.95% | 6.46% | 17.39% |

---

### Scale: 50 Items Evaluation Summary

#### 1. Words WITH Context (Scale: 50 Words)
| Model Name | Exact Word Match Acc (%) | Char Diac Acc (%) | Case-Ending (I'rab) Acc (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: |
| **Hadith** | **84.00%** | 90.53% | 90.24% | 52.8s |
| **Hadith_Quran** | **78.00%** | 87.89% | 87.80% | 55.1s |
| **Quran** | **10.00%** | 45.79% | 26.83% | 60.3s |
| **Tashkeela** | **84.00%** | 93.16% | 95.12% | 48.0s |

#### 2. Words WITHOUT Context + CAMeL Tools Validation (Scale: 50 Words)
| Model Name | Gold Exact Match (%) | **CAMeL Morphological Validity (%)** | Char Diac Acc (%) | Case Acc (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | 12.00% | **32.00%** | 42.63% | 24.39% | 1.0s |
| **Hadith_Quran** | 8.00% | **36.00%** | 41.05% | 14.63% | 0.9s |
| **Quran** | 2.00% | **32.00%** | 31.58% | 4.88% | 0.9s |
| **Tashkeela** | 12.00% | **36.00%** | 46.84% | 12.20% | 1.0s |

#### 3. Sentences WITH Context (Method B - Scale: 50 Sentences)
| Model Name | Char Acc (%) | Case Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **91.40%** | **85.92%** | 8.60% | 21.79% | 5.90% | 15.63% |
| **Hadith_Quran** | **91.32%** | **84.55%** | 8.68% | 23.83% | 5.63% | 15.95% |
| **Quran** | **57.80%** | **7.06%** | 42.20% | 130.33% | 32.96% | 109.29% |
| **Tashkeela** | **91.43%** | **87.90%** | 8.57% | 22.05% | 6.17% | 17.14% |

---

### Scale: 100 Items Evaluation Summary

#### 1. Words WITH Context (Scale: 100 Words)
| Model Name | Exact Word Match Acc (%) | Char Diac Acc (%) | Case-Ending (I'rab) Acc (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: |
| **Hadith** | **75.00%** | 87.31% | 89.87% | 151.0s |
| **Hadith_Quran** | **71.00%** | 86.01% | 86.08% | 151.2s |
| **Quran** | **15.00%** | 43.78% | 34.18% | 181.0s |
| **Tashkeela** | **78.00%** | 89.12% | 91.14% | 142.3s |

#### 2. Words WITHOUT Context + CAMeL Tools Validation (Scale: 100 Words)
| Model Name | Gold Exact Match (%) | **CAMeL Morphological Validity (%)** | Char Diac Acc (%) | Case Acc (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | 13.00% | **33.00%** | 42.75% | 21.52% | 2.0s |
| **Hadith_Quran** | 13.00% | **34.00%** | 44.56% | 20.25% | 1.9s |
| **Quran** | 1.00% | **24.00%** | 29.02% | 2.53% | 1.9s |
| **Tashkeela** | 17.00% | **37.00%** | 48.19% | 16.46% | 1.9s |

#### 3. Sentences WITH Context (Method B - Scale: 100 Sentences)
| Model Name | Char Acc (%) | Case Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **91.47%** | **86.25%** | 8.53% | 21.77% | 5.89% | 15.56% |
| **Hadith_Quran** | **91.26%** | **85.32%** | 8.74% | 23.69% | 5.85% | 16.50% |
| **Quran** | **57.85%** | **7.04%** | 42.15% | 129.83% | 32.85% | 108.60% |
| **Tashkeela** | **91.49%** | **87.84%** | 8.51% | 22.57% | 6.11% | 17.69% |

---
