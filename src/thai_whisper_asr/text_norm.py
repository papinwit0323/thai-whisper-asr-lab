"""Thai Unicode normalization and pure-Python CER / WER engine.

Why Thai ASR needs custom normalization before scoring:
1. Thai text contains visually identical double-vowel typos like `เเ` (U+0E40 U+0E40)
   instead of `แ` (U+0E41), plus invisible zero-width chars (`\\u200b`, `\\ufeff`).
   Without normalizing these first, a completely correct transcript gets penalized!
2. Thai has NO spaces between words, so standard space-split WER treats an entire
   sentence as 1 giant word! We compute:
   - **CER (Character Error Rate):** primary metric (strips whitespace, immune to tokenizer errors).
   - **WER (Word Error Rate):** segments Thai with `pythainlp` (`newmm`) when installed,
     falling back cleanly to whitespace tokenization on minimal environments.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Any

# Invisible zero-width characters & BOM often emitted by datasets/tokenizers
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
# Common punctuation ignored in standard ASR CER/WER evaluation
_PUNCT_RE = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~ๆฯ“”‘’—–…]")
_MULTI_SPACE_RE = re.compile(r"\s+")
# Common Thai keyboard/OCR artifact: double Sara E (`เเ`) -> Sara Ae (`แ`)
_DOUBLE_SARA_E_RE = re.compile(r"\u0e40\u0e40")
# Duplicate tone marks / leading vowels
_DUP_SARA_AM_RE = re.compile(r"\u0e4d\u0e32")  # Nikhahit + Sara Aa -> Sara Am (`ำ`)


def normalize_thai_text(text: str, keep_spaces: bool = True) -> str:
    """Apply canonical Thai ASR normalization for fair CER/WER evaluation."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFC", text)
    s = _ZERO_WIDTH_RE.sub("", s)
    s = _DOUBLE_SARA_E_RE.sub("\u0e41", s)  # เเ -> แ
    s = _DUP_SARA_AM_RE.sub("\u0e33", s)    # ํ + า -> ำ
    s = _PUNCT_RE.sub(" ", s)
    s = s.lower()
    if keep_spaces:
        return _MULTI_SPACE_RE.sub(" ", s).strip()
    return _MULTI_SPACE_RE.sub("", s).strip()


def tokenize_thai_words(text: str, engine: str = "newmm") -> list[str]:
    """Segment normalized Thai text into words (uses `pythainlp` when available)."""
    norm = normalize_thai_text(text, keep_spaces=True)
    if not norm:
        return []
    try:
        from pythainlp.tokenize import word_tokenize

        return [tok for tok in word_tokenize(norm, engine=engine, keep_whitespace=False) if tok.strip()]
    except ImportError:
        return norm.split()


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Exact Wagner-Fischer edit distance (works for both char strings and token lists)."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[m]


def compute_cer(prediction: str, reference: str) -> float:
    """Single-utterance Character Error Rate (whitespace-stripped after Thai normalization)."""
    pred_norm = normalize_thai_text(prediction, keep_spaces=False)
    ref_norm = normalize_thai_text(reference, keep_spaces=False)
    if not ref_norm:
        return 0.0 if not pred_norm else 1.0
    return levenshtein_distance(pred_norm, ref_norm) / len(ref_norm)


def compute_wer(prediction: str, reference: str) -> float:
    """Single-utterance Word Error Rate (uses `pythainlp` Thai word segmentation when installed)."""
    pred_tokens = tokenize_thai_words(prediction)
    ref_tokens = tokenize_thai_words(reference)
    if not ref_tokens:
        return 0.0 if not pred_tokens else 1.0
    return levenshtein_distance(pred_tokens, ref_tokens) / len(ref_tokens)


def compute_corpus_cer_wer(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Corpus-level micro-averaged CER and WER (total edits / total reference length)."""
    if len(predictions) != len(references):
        raise ValueError(
            f"Length mismatch: len(predictions)={len(predictions)} vs len(references)={len(references)}"
        )
    char_edits = 0
    char_total = 0
    word_edits = 0
    word_total = 0

    for pred, ref in zip(predictions, references):
        p_c = normalize_thai_text(pred, keep_spaces=False)
        r_c = normalize_thai_text(ref, keep_spaces=False)
        char_edits += levenshtein_distance(p_c, r_c)
        char_total += len(r_c)

        p_w = tokenize_thai_words(pred)
        r_w = tokenize_thai_words(ref)
        word_edits += levenshtein_distance(p_w, r_w)
        word_total += len(r_w)

    return {
        "cer": (char_edits / char_total) if char_total else 0.0,
        "wer": (word_edits / word_total) if word_total else 0.0,
        "char_edits": float(char_edits),
        "char_total": float(char_total),
        "word_edits": float(word_edits),
        "word_total": float(word_total),
    }
