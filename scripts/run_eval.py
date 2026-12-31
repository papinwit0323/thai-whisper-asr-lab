"""CLI runner for Thai ASR CER/WER/RTF evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thai_whisper_asr.eval import run_eval  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base or fine-tuned Whisper Thai ASR.")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="openai/whisper-large-v3-turbo")
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    summary = run_eval(
        run_name=args.run_name,
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        split=args.split,
        max_samples=args.max_samples,
        results_dir=args.results_dir,
    )
    print(
        f"[{summary['run_name']}] CER: {summary['cer']*100:.2f}% | "
        f"WER: {summary['wer']*100:.2f}% | RTF: {summary['rtf']}"
    )


if __name__ == "__main__":
    main()
