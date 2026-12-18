"""ArabicWordBERT FDA-MLM Training CLI for Pure Hadith Benchmark (35,000 steps).

Entrypoint forwarding to src.pipelines.train.
"""

from src.pipelines.train import main

if __name__ == "__main__":
    main()
