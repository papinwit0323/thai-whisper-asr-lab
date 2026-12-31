import pytest

from thai_whisper_asr.text_norm import (
    compute_cer,
    compute_corpus_cer_wer,
    compute_wer,
    levenshtein_distance,
    normalize_thai_text,
)


def test_normalize_thai_double_sara_e_and_sara_am_and_zero_width():
    # `เเ` (\u0e40\u0e40) -> `แ` (\u0e41), zero-width removed, `ํา` -> `ำ`
    raw = "\u200bเเม่น\u0e4d\u0e32\ufeff."
    assert normalize_thai_text(raw, keep_spaces=False) == "แม่นำ"


def test_normalize_strips_punctuation_and_spaces_for_cer():
    assert normalize_thai_text("สวัสดี, ครับ!!", keep_spaces=False) == "สวัสดีครับ"
    assert normalize_thai_text("AI   Engineer.", keep_spaces=True) == "ai engineer"


def test_levenshtein_distance_exact():
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert levenshtein_distance("", "abc") == 3


def test_compute_cer_and_wer():
    assert compute_cer("เเม่", "แม่") == 0.0
    assert compute_cer("สวัสดีครับ", "สวัสดีค่ะ") > 0.0
    assert compute_wer("hello world", "hello there") == pytest.approx(0.5)
    assert compute_cer("", "") == 0.0
    assert compute_cer("abc", "") == 1.0


def test_corpus_cer_wer_micro_average():
    res = compute_corpus_cer_wer(["สวัสดี", "hello world"], ["สวัสดี", "hello earth"])
    assert res["char_edits"] == 4.0  # w->e, o->a, l->t, d->h (r unchanged)
    assert res["cer"] == pytest.approx(res["char_edits"] / res["char_total"])
    assert res["word_edits"] == 1.0
    assert res["word_total"] == 3.0
    assert res["wer"] == pytest.approx(1.0 / 3.0)


def test_corpus_length_mismatch_raises():
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_corpus_cer_wer(["a"], ["a", "b"])
