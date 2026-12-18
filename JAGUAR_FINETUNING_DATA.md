# Jaguar Hadith Fine-tuning Data

The prepared Jaguar Hadith splits are intended for fine-tuning and are stored as
one record per physical text line.

Splits:

- `data_preprocessed/jaguar/train.txt`: 42,165 records
- `data_preprocessed/jaguar/val.txt`: 2,342 records
- `data_preprocessed/jaguar/test.txt`: 2,344 records

The source CSV contained 46,891 rows and 46,851 unique kept lines after
preprocessing and minimum-length filtering. The prepared split files contain
no blank lines.

## Line-safety rule

The preparation step removes embedded carriage-return/newline characters and
normalizes each record to one physical line. Do not remove line breaks globally
after splitting: normalize each source record first, then write exactly one
normalized Hadith per line.

The preparation script in the source project should be used with care:

1. Read the CSV with `csv.DictReader` rather than splitting raw text lines.
2. Select `text_ar`.
3. Normalize/unicodedata-clean the field.
4. Replace/remove embedded line terminators.
5. De-duplicate and shuffle records.
6. Write train/validation/test with `"\n".join(lines)`.

This repository's `.txt` split files should be validated before training:

```powershell
D:\hadith_venv\Scripts\python.exe -c "from pathlib import Path; ps=[Path('data_preprocessed/jaguar/train.txt'),Path('data_preprocessed/jaguar/val.txt'),Path('data_preprocessed/jaguar/test.txt')]; [print(p, len(p.read_text(encoding='utf-8').splitlines()), sum(not s.strip() for s in p.read_text(encoding='utf-8').splitlines())) for p in ps]"
```

