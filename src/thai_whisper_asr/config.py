"""Experiment config dataclass, YAML loader, and validation for Thai Whisper ASR."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

_SCI_NOTATION_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$")

_INT_FIELDS = (
    "sampling_rate",
    "max_label_tokens",
    "lora_r",
    "lora_alpha",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "gradient_accumulation_steps",
    "max_steps",
    "warmup_steps",
    "eval_steps",
    "save_steps",
    "logging_steps",
    "generation_max_length",
    "max_train_samples",
    "max_eval_samples",
    "seed",
)

_FLOAT_FIELDS = (
    "min_duration_sec",
    "max_duration_sec",
    "lora_dropout",
    "learning_rate",
    "weight_decay",
    "mask_time_prob",
    "mask_feature_prob",
)


@dataclass
class ASRConfig:
    """Single source of truth for one Whisper Thai ASR experiment."""

    run_name: str
    model_name: str = "openai/whisper-large-v3-turbo"
    dataset_name: str = "google/fleurs"
    dataset_config: str = "th_th"
    language: str = "th"
    task: str = "transcribe"

    # Audio filtering
    sampling_rate: int = 16000
    min_duration_sec: float = 0.5
    max_duration_sec: float = 30.0
    max_label_tokens: int = 448
    max_train_samples: int = 2800
    max_eval_samples: int = 400

    # Adaptation mode ("lora" or "full")
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "out_proj"]
    )

    # SpecAugment regularization (crucial on small ~3k-row datasets to stop overfitting!)
    apply_spec_augment: bool = True
    mask_time_prob: float = 0.05
    mask_feature_prob: float = 0.04

    # Training hyperparameters (safe for L4 24GB AND blazing fast on A100)
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_steps: int = 400
    warmup_steps: int = 40
    lr_scheduler_type: str = "cosine"
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    eval_steps: int = 100
    save_steps: int = 100
    logging_steps: int = 20
    generation_max_length: int = 225
    seed: int = 42

    # Paths
    output_dir: str = "outputs"
    results_dir: str = "results"
    report_to: str = "none"


_KNOWN_FIELDS = frozenset(f.name for f in fields(ASRConfig))


def _coerce_yaml_values(raw: dict[str, Any]) -> dict[str, Any]:
    coerced = dict(raw)
    for name in _FLOAT_FIELDS:
        val = coerced.get(name)
        if isinstance(val, str) and _SCI_NOTATION_RE.match(val.strip()):
            coerced[name] = float(val.strip())
    return coerced


def _is_pos_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def validate_config(cfg: ASRConfig) -> None:
    if not isinstance(cfg.run_name, str) or not cfg.run_name.strip():
        raise ValueError("run_name must be a non-empty string.")
    if not isinstance(cfg.model_name, str) or not cfg.model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    for name in _INT_FIELDS:
        if not _is_pos_int(getattr(cfg, name)):
            raise ValueError(f"{name} must be a positive integer, got {getattr(cfg, name)!r}.")
    for name in _FLOAT_FIELDS:
        if not _is_finite_num(getattr(cfg, name)):
            raise ValueError(f"{name} must be a finite number, got {getattr(cfg, name)!r}.")

    if cfg.min_duration_sec >= cfg.max_duration_sec or cfg.min_duration_sec < 0.0:
        raise ValueError("Require 0 <= min_duration_sec < max_duration_sec.")
    if cfg.max_duration_sec > 30.0:
        raise ValueError("Whisper log-mel encoder accepts at most 30.0s chunks.")
    if cfg.sampling_rate != 16000:
        raise ValueError("Whisper expects sampling_rate=16000.")
    if cfg.learning_rate <= 0.0:
        raise ValueError("learning_rate must be > 0.")
    if not (0.0 <= cfg.lora_dropout < 1.0):
        raise ValueError("lora_dropout must be in [0.0, 1.0).")
    if not (0.0 <= cfg.mask_time_prob < 1.0) or not (0.0 <= cfg.mask_feature_prob < 1.0):
        raise ValueError("SpecAugment mask probabilities must be in [0.0, 1.0).")
    if cfg.bf16 and cfg.fp16:
        raise ValueError("Choose at most one of bf16 or fp16, not both.")
    if cfg.use_lora and (not cfg.target_modules or not isinstance(cfg.target_modules, list)):
        raise ValueError("target_modules must be a non-empty list when use_lora=True.")


def load_config(path: str | Path) -> ASRConfig:
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}.")
    unknown = sorted(set(raw) - _KNOWN_FIELDS)
    if unknown:
        raise ValueError(f"Unknown config key(s) in {cfg_path}: {unknown}")
    cfg = ASRConfig(**_coerce_yaml_values(raw))
    validate_config(cfg)
    return cfg


def config_to_dict(cfg: ASRConfig) -> dict[str, Any]:
    return asdict(cfg)
