import ast
import json
from pathlib import Path

import pytest

from thai_whisper_asr.config import load_config
from thai_whisper_asr.data import get_transcript_column, is_valid_audio_sample
from thai_whisper_asr.eval import score_asr_predictions
from thai_whisper_asr.plot import generate_asr_plots
from thai_whisper_asr.train import build_seq2seq_kwargs

ROOT = Path(__file__).resolve().parent.parent
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_data_helpers():
    assert get_transcript_column(["audio", "raw_transcription", "transcription"]) == "raw_transcription"
    assert get_transcript_column(["audio", "sentence"]) == "sentence"
    assert is_valid_audio_sample(3.2, "สวัสดีครับ") is True
    assert is_valid_audio_sample(0.2, "สวัสดี") is False
    assert is_valid_audio_sample(31.0, "สวัสดี") is False
    assert is_valid_audio_sample(3.0, "   ") is False


def test_build_seq2seq_kwargs_handles_transformers_4x_and_5x():
    cfg = load_config(ROOT / "configs" / "whisper_th_lora.yaml")
    kw4 = build_seq2seq_kwargs(cfg, supported_params={"output_dir", "evaluation_strategy", "learning_rate"})
    assert kw4["evaluation_strategy"] == "steps"
    assert "eval_strategy" not in kw4
    kw5 = build_seq2seq_kwargs(cfg, supported_params={"output_dir", "eval_strategy", "learning_rate"})
    assert kw5["eval_strategy"] == "steps"


def test_score_asr_predictions_and_rtf():
    refs = ["สวัสดีครับ", "hello world"]
    preds = ["สวัสดีครับ", "hello earth"]
    recs, summary = score_asr_predictions(refs, preds, durations_sec=[2.0, 2.0], total_infer_sec=0.8)
    assert len(recs) == 2
    assert recs[0]["cer"] == 0.0
    assert summary["rtf"] == pytest.approx(0.2)
    assert summary["total_audio_sec"] == pytest.approx(4.0)


def test_generate_asr_plots_and_notebook_valid(tmp_path):
    for run, cer, wer in (("base", 0.28, 0.45), ("whisper_th_lora", 0.11, 0.22)):
        d = tmp_path / run
        d.mkdir()
        (d / "eval.json").write_text(json.dumps({"cer": cer, "wer": wer}), encoding="utf-8")
        (d / "eval_predictions.jsonl").write_text(
            json.dumps({"id": "utt_0000", "reference": "วันนี้อากาศดี", "prediction": "วันนี้ อากาศดี" if run != "base" else "วันนี้อาการดี", "cer": cer}) + "\n",
            encoding="utf-8",
        )
    (tmp_path / "whisper_th_lora" / "metrics.jsonl").write_text(
        json.dumps({"step": 20, "loss": 1.2, "eval_cer": 0.18}) + "\n"
        + json.dumps({"step": 40, "loss": 0.7, "eval_cer": 0.11}) + "\n",
        encoding="utf-8",
    )
    created = generate_asr_plots(tmp_path)
    assert {p.name for p in created} == {"training_curves.png", "cer_wer_comparison.png", "transcript_diff_card.png"}
    for p in created:
        assert p.read_bytes().startswith(PNG_MAGIC)

    nb_path = ROOT / "notebooks" / "colab_whisper_th_asr.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = []
        for line in "".join(cell["source"]).splitlines():
            st = line.lstrip()
            if st.startswith(("!", "%")):
                lines.append(line[: len(line) - len(st)] + "pass")
            else:
                lines.append(line)
        ast.parse("\n".join(lines), filename=f"cell_{idx}.py")
