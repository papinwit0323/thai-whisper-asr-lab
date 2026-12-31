"""Whisper audio filtering & Seq2Seq padding collator helpers (lazy torch import)."""

from __future__ import annotations

from typing import Any


def get_transcript_column(column_names: list[str]) -> str:
    """Resolve transcript column name across FLEURS (`transcription`/`raw_transcription`) & CV (`sentence`)."""
    for candidate in ("raw_transcription", "transcription", "sentence", "text"):
        if candidate in column_names:
            return candidate
    raise ValueError(f"Could not find transcript column in dataset columns: {column_names}")


def is_valid_audio_sample(
    duration_sec: float,
    transcript: str,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 30.0,
) -> bool:
    """Keep utterances within Whisper's 30s log-mel chunk window with non-empty transcripts."""
    if not isinstance(transcript, str) or not transcript.strip():
        return False
    return min_duration_sec <= duration_sec <= max_duration_sec


def make_speech_seq2seq_collator(processor: Any):
    """Build a DataCollator that pads log-mel `input_features` and masks pad labels with -100."""
    import torch

    class _DataCollatorSpeechSeq2SeqWithPadding:
        def __init__(self, proc: Any) -> None:
            self.processor = proc

        def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
            input_features = [{"input_features": f["input_features"]} for f in features]
            batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

            label_features = [{"input_ids": f["labels"]} for f in features]
            labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

            # Replace padding with -100 so CrossEntropyLoss ignores padded positions
            labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

            # Remove leading BOS token if tokenizer added it (Whisper adds it inside generate)
            bos_id = self.processor.tokenizer.bos_token_id
            if bos_id is not None and labels.shape[1] > 0 and (labels[:, 0] == bos_id).all().cpu().item():
                labels = labels[:, 1:]

            batch["labels"] = labels
            return batch

    return _DataCollatorSpeechSeq2SeqWithPadding(processor)
