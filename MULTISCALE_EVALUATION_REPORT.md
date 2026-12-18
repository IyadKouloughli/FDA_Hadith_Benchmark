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

#### 2. Words WITHOUT Context + CAMeL Tools Validation (Scale: 10 Words)
| Model Name | Gold Exact Match (%) | **CAMeL Morphological Validity (%)** | Char Diac Acc (%) | Case Acc (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | 20.00% | **40.00%** | 50.00% | 33.33% | 0.2s |

#### 3. Sentences WITH Context (Method B - Scale: 10 Sentences)
| Model Name | Char Acc (%) | Case Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **92.20%** | **88.14%** | 7.80% | 20.16% | 5.48% | 14.82% |

---

### Scale: 50 Items Evaluation Summary

#### 1. Words WITH Context (Scale: 50 Words)
| Model Name | Exact Word Match Acc (%) | Char Diac Acc (%) | Case-Ending (I'rab) Acc (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: |
| **Hadith** | **84.00%** | 90.53% | 90.24% | 52.8s |

#### 2. Words WITHOUT Context + CAMeL Tools Validation (Scale: 50 Words)
| Model Name | Gold Exact Match (%) | **CAMeL Morphological Validity (%)** | Char Diac Acc (%) | Case Acc (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | 12.00% | **32.00%** | 42.63% | 24.39% | 1.0s |

#### 3. Sentences WITH Context (Method B - Scale: 50 Sentences)
| Model Name | Char Acc (%) | Case Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **91.40%** | **85.92%** | 8.60% | 21.79% | 5.90% | 15.63% |

---

### Scale: 100 Items Evaluation Summary

#### 1. Words WITH Context (Scale: 100 Words)
| Model Name | Exact Word Match Acc (%) | Char Diac Acc (%) | Case-Ending (I'rab) Acc (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: |
| **Hadith** | **75.00%** | 87.31% | 89.87% | 151.0s |

#### 2. Words WITHOUT Context + CAMeL Tools Validation (Scale: 100 Words)
| Model Name | Gold Exact Match (%) | **CAMeL Morphological Validity (%)** | Char Diac Acc (%) | Case Acc (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | 13.00% | **33.00%** | 42.75% | 21.52% | 2.0s |

#### 3. Sentences WITH Context (Method B - Scale: 100 Sentences)
| Model Name | Char Acc (%) | Case Acc (%) | DER (with CE, %) | WER (with CE, %) | DER-NC (%) | WER-NC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hadith** | **91.47%** | **86.25%** | 8.53% | 21.77% | 5.89% | 15.56% |

---
