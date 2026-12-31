"""CLI runner to generate Thai ASR comparison charts and transcript diff card."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thai_whisper_asr.plot import generate_asr_plots  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Thai Whisper ASR plots.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    created = generate_asr_plots(args.results_dir, args.out_dir)
    for p in created:
        print(f"Generated {p}")


if __name__ == "__main__":
    main()
