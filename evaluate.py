"""ArabicWordBERT FDA-MLM Evaluation CLI for Tashkeela Benchmark.

Entrypoint forwarding to src.pipelines.evaluate.
"""

from src.pipelines.evaluate import evaluate_checkpoint, main

__all__ = ["evaluate_checkpoint", "main"]

if __name__ == "__main__":
    main()
