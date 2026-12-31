from pathlib import Path
import math
import pytest

from thai_whisper_asr.config import ASRConfig, config_to_dict, load_config, validate_config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_load_all_shipped_configs():
    cfgs = {n: load_config(CONFIG_DIR / f"{n}.yaml") for n in ("smoke", "whisper_th_lora", "whisper_th_full")}
    assert cfgs["whisper_th_lora"].use_lora is True
    assert cfgs["whisper_th_full"].use_lora is False
    assert cfgs["whisper_th_lora"].model_name == "openai/whisper-large-v3-turbo"
    assert cfgs["whisper_th_lora"].dataset_name == "google/fleurs"
    assert cfgs["whisper_th_lora"].dataset_config == "th_th"
    assert cfgs["whisper_th_lora"].learning_rate == 1e-4
    assert cfgs["whisper_th_full"].learning_rate == 1e-5
    assert isinstance(config_to_dict(cfgs["smoke"]), dict)


def test_reject_invalid_configs(tmp_path):
    with pytest.raises(ValueError, match="30.0s"):
        validate_config(ASRConfig(run_name="x", max_duration_sec=45.0))
    with pytest.raises(ValueError, match="16000"):
        validate_config(ASRConfig(run_name="x", sampling_rate=44100))
    with pytest.raises(ValueError, match="bf16 or fp16"):
        validate_config(ASRConfig(run_name="x", bf16=True, fp16=True))
    with pytest.raises(ValueError, match="finite number"):
        validate_config(ASRConfig(run_name="x", learning_rate=math.nan))
    bad = tmp_path / "bad.yaml"
    bad.write_text("run_name: x\nextra_field: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(bad)
