"""Deterministic Thai ASR evaluation: corpus CER, WER, and Real-Time Factor (RTF)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from thai_whisper_asr.data import get_transcript_column
from thai_whisper_asr.text_norm import compute_cer, compute_corpus_cer_wer, compute_wer


def score_asr_predictions(
    references: list[str],
    predictions: list[str],
    durations_sec: list[float] | None = None,
    total_infer_sec: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute per-utterance & corpus CER/WER plus optional Real-Time Factor (RTF)."""
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have the same length.")

    corpus = compute_corpus_cer_wer(predictions, references)
    records: list[dict[str, Any]] = []
    for i, (ref, pred) in enumerate(zip(references, predictions)):
        dur = durations_sec[i] if durations_sec is not None else None
        records.append(
            {
                "id": f"utt_{i:04d}",
                "reference": ref,
                "prediction": pred,
                "cer": round(compute_cer(pred, ref), 4),
                "wer": round(compute_wer(pred, ref), 4),
                "duration_sec": round(dur, 2) if dur is not None else None,
            }
        )

    total_audio_sec = sum(durations_sec) if durations_sec else 0.0
    rtf = (
        (total_infer_sec / total_audio_sec)
        if (total_infer_sec is not None and total_audio_sec > 0.0)
        else None
    )
    summary = {
        "num_samples": len(references),
        "cer": round(corpus["cer"], 5),
        "wer": round(corpus["wer"], 5),
        "total_audio_sec": round(total_audio_sec, 2),
        "total_infer_sec": round(total_infer_sec, 2) if total_infer_sec is not None else None,
        "rtf": round(rtf, 4) if rtf is not None else None,
    }
    return records, summary


def run_eval(
    run_name: str,
    model_name: str = "openai/whisper-large-v3-turbo",
    adapter_path: str | None = None,
    dataset_name: str = "google/fleurs",
    dataset_config: str = "th_th",
    split: str = "test",
    max_samples: int = 300,
    language: str = "th",
    task: str = "transcribe",
    results_dir: str | Path = "results",
) -> dict[str, Any]:
    """Evaluate base or LoRA-adapted Whisper-v3-turbo on Thai speech."""
    import torch
    from datasets import Audio, load_dataset
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    out_dir = Path(results_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    processor = WhisperProcessor.from_pretrained(model_name, language=language, task=task)
    base_model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype).to(device)
    if adapter_path:
        from peft import PeftModel

        # Support either LoRA adapter directory or full fine-tuned checkpoint directory
        if (Path(adapter_path) / "adapter_config.json").exists():
            model = PeftModel.from_pretrained(base_model, adapter_path).to(device)
        else:
            model = WhisperForConditionalGeneration.from_pretrained(adapter_path, torch_dtype=dtype).to(device)
    else:
        model = base_model

    model.eval()
    model.config.forced_decoder_ids = None
    model.generation_config.language = language
    model.generation_config.task = task
    model.generation_config.forced_decoder_ids = None

    ds = load_dataset(dataset_name, dataset_config, split=split)
    text_col = get_transcript_column(ds.column_names)
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    if len(ds) > max_samples:
        ds = ds.select(range(max_samples))

    references: list[str] = []
    predictions: list[str] = []
    durations: list[float] = []

    t0 = time.monotonic()
    for row in ds:
        audio = row["audio"]
        arr = audio["array"]
        sr = audio["sampling_rate"]
        durations.append(len(arr) / float(sr))
        references.append(str(row[text_col] or "").strip())

        feats = processor.feature_extractor(arr, sampling_rate=sr, return_tensors="pt").input_features
        feats = feats.to(device=device, dtype=dtype)
        with torch.inference_mode():
            pred_ids = model.generate(feats, language=language, task=task, max_new_tokens=225)
        predictions.append(processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)[0].strip())
    total_infer_sec = time.monotonic() - t0

    records, summary = score_asr_predictions(references, predictions, durations, total_infer_sec)
    summary["run_name"] = run_name
    summary["model_name"] = model_name
    summary["adapter_path"] = adapter_path
    summary["split"] = split

    with (out_dir / "eval_predictions.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (out_dir / "eval.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
