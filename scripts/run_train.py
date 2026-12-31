"""CLI runner for Whisper-large-v3-turbo Thai ASR fine-tuning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thai_whisper_asr.config import load_config, validate_config  # noqa: E402
from thai_whisper_asr.train import run_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Whisper-large-v3-turbo on Thai ASR.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--override-max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.override_max_steps is not None:
        cfg.max_steps = args.override_max_steps
    if args.batch_size is not None:
        cfg.per_device_train_batch_size = args.batch_size
    validate_config(cfg)

    out = run_training(cfg)
    print(f"Saved model/adapter to {out}")


if __name__ == "__main__":
    main()
