"""ArabicWordBERT FDA-MLM Text Diacritization CLI for Tashkeela Benchmark.

Entrypoint forwarding to src.pipelines.diacritize.
"""

from src.pipelines.diacritize import diacritize, diacritize_batch, load_fda_model, main

__all__ = ["diacritize", "diacritize_batch", "load_fda_model", "main"]

if __name__ == "__main__":
    main()
