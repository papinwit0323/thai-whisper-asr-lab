"""Whisper-large-v3-turbo LoRA & Full fine-tuning runner (lazy GPU imports)."""

from __future__ import annotations

import inspect
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from thai_whisper_asr.config import ASRConfig, config_to_dict, validate_config
from thai_whisper_asr.data import get_transcript_column, is_valid_audio_sample, make_speech_seq2seq_collator
from thai_whisper_asr.text_norm import compute_corpus_cer_wer


def build_seq2seq_kwargs(
    cfg: ASRConfig,
    supported_params: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Build `Seq2SeqTrainingArguments` kwargs safe across `transformers` 4.x and 5.x."""
    kwargs: dict[str, Any] = {
        "output_dir": str(Path(cfg.output_dir) / cfg.run_name),
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "learning_rate": cfg.learning_rate,
        "weight_decay": cfg.weight_decay,
        "warmup_steps": cfg.warmup_steps,
        "max_steps": cfg.max_steps,
        "lr_scheduler_type": cfg.lr_scheduler_type,
        "bf16": cfg.bf16,
        "fp16": cfg.fp16,
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "eval_strategy": "steps",
        "eval_steps": cfg.eval_steps,
        "save_steps": cfg.save_steps,
        "logging_steps": cfg.logging_steps,
        "predict_with_generate": True,
        "generation_max_length": cfg.generation_max_length,
        "load_best_model_at_end": True,
        "metric_for_best_model": "cer",
        "greater_is_better": False,
        "save_total_limit": 2,
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "seed": cfg.seed,
        "report_to": cfg.report_to,
    }

    if supported_params is not None:
        # Handle older transformers 4.x (`evaluation_strategy` instead of `eval_strategy`)
        if "eval_strategy" not in supported_params and "evaluation_strategy" in supported_params:
            kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
        for key in list(kwargs.keys()):
            if key not in supported_params:
                kwargs.pop(key)

    return kwargs


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_training(cfg: ASRConfig) -> Path:
    """Fine-tune `openai/whisper-large-v3-turbo` on Thai ASR (`google/fleurs`, `th_th`)."""
    validate_config(cfg)

    import torch
    from datasets import Audio, load_dataset
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        TrainerCallback,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    results_dir = Path(cfg.results_dir) / cfg.run_name
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    out_dir = Path(cfg.output_dir) / cfg.run_name
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)

    start_iso = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()

    print(f"Loading dataset {cfg.dataset_name} ({cfg.dataset_config}) ...")
    ds = load_dataset(cfg.dataset_name, cfg.dataset_config)
    train_ds = ds["train"]
    eval_ds = ds["validation"] if "validation" in ds else ds["test"]

    text_col = get_transcript_column(train_ds.column_names)
    train_ds = train_ds.cast_column("audio", Audio(sampling_rate=cfg.sampling_rate))
    eval_ds = eval_ds.cast_column("audio", Audio(sampling_rate=cfg.sampling_rate))

    if len(train_ds) > cfg.max_train_samples:
        train_ds = train_ds.shuffle(seed=cfg.seed).select(range(cfg.max_train_samples))
    if len(eval_ds) > cfg.max_eval_samples:
        eval_ds = eval_ds.select(range(cfg.max_eval_samples))

    processor = WhisperProcessor.from_pretrained(
        cfg.model_name, language=cfg.language, task=cfg.task
    )

    def prepare_batch(batch: dict[str, Any]) -> dict[str, Any]:
        audio = batch["audio"]
        arr = audio["array"]
        sr = audio["sampling_rate"]
        dur = len(arr) / float(sr) if sr else 0.0
        transcript = str(batch[text_col] or "").strip()
        batch["is_valid"] = is_valid_audio_sample(
            dur, transcript, cfg.min_duration_sec, cfg.max_duration_sec
        )
        batch["input_features"] = processor.feature_extractor(arr, sampling_rate=sr).input_features[0]
        labels = processor.tokenizer(transcript, truncation=True, max_length=cfg.max_label_tokens).input_ids
        batch["labels"] = labels
        return batch

    keep_cols_train = train_ds.column_names
    train_ds = train_ds.map(prepare_batch, remove_columns=keep_cols_train)
    train_ds = train_ds.filter(lambda x: x["is_valid"]).remove_columns(["is_valid"])

    keep_cols_eval = eval_ds.column_names
    eval_ds = eval_ds.map(prepare_batch, remove_columns=keep_cols_eval)
    eval_ds = eval_ds.filter(lambda x: x["is_valid"]).remove_columns(["is_valid"])
    print(f"Prepared {len(train_ds)} train / {len(eval_ds)} eval utterances.")

    dtype = torch.bfloat16 if cfg.bf16 else (torch.float16 if cfg.fp16 else torch.float32)
    model = WhisperForConditionalGeneration.from_pretrained(cfg.model_name, torch_dtype=dtype)

    # Modern transformers Whisper API: set language/task on generation_config (NOT deprecated forced_decoder_ids!)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.language = cfg.language
    model.generation_config.task = cfg.task
    model.generation_config.forced_decoder_ids = None
    if cfg.apply_spec_augment:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = cfg.mask_time_prob
        model.config.mask_feature_prob = cfg.mask_feature_prob
    if cfg.gradient_checkpointing:
        model.config.use_cache = False

    if cfg.use_lora:
        from peft import LoraConfig, get_peft_model

        if cfg.gradient_checkpointing:
            model.enable_input_require_grads()
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.target_modules,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    def compute_metrics(pred) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        scores = compute_corpus_cer_wer(pred_str, label_str)
        return {"cer": scores["cer"], "wer": scores["wer"]}

    class _JSONLLogger(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            rec = {
                "step": int(state.global_step),
                "epoch": float(state.epoch) if state.epoch is not None else None,
                "elapsed_sec": round(time.monotonic() - t0, 2),
                "loss": logs.get("loss"),
                "eval_loss": logs.get("eval_loss"),
                "eval_cer": logs.get("eval_cer"),
                "eval_wer": logs.get("eval_wer"),
                "learning_rate": logs.get("learning_rate"),
            }
            append_jsonl(metrics_path, rec)

    supported = frozenset(inspect.signature(Seq2SeqTrainingArguments.__init__).parameters)
    t_kwargs = build_seq2seq_kwargs(cfg, supported_params=supported)
    # Handle transformers 4.x (`tokenizer=`) vs 5.x (`processing_class=`)
    trainer_params = frozenset(inspect.signature(Seq2SeqTrainer.__init__).parameters)
    proc_kw = {"processing_class": processor.feature_extractor} if "processing_class" in trainer_params else {"tokenizer": processor.feature_extractor}

    trainer = Seq2SeqTrainer(
        args=Seq2SeqTrainingArguments(**t_kwargs),
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=make_speech_seq2seq_collator(processor),
        compute_metrics=compute_metrics,
        callbacks=[_JSONLLogger()],
        **proc_kw,
    )

    trainer.train()
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    (out_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config_to_dict(cfg), sort_keys=False), encoding="utf-8"
    )

    elapsed_sec = time.monotonic() - t0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else None
    )
    meta = {
        "run_name": cfg.run_name,
        "model_name": cfg.model_name,
        "use_lora": cfg.use_lora,
        "gpu_name": gpu_name,
        "start_utc": start_iso,
        "end_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_vram_gb": peak_vram,
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds),
    }
    (results_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return adapter_dir
