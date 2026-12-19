"""Unit tests for CER, word-level accuracy, and exact-match accuracy."""

from __future__ import annotations

from app.utils.metrics import compute_transliteration_metrics, levenshtein_distance


def test_levenshtein_distance() -> None:
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("abc", "abc") == 0
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("வணக்கம்", "வணக்கம்") == 0


def test_word_accuracy_distinct_from_one_minus_cer() -> None:
    preds = ["abcX", "hello"]
    refs = ["abcd", "hello"]
    summary = compute_transliteration_metrics(preds, refs, avg_inference_time_ms=12.5)
    # 1 edit out of 9 reference chars -> CER = 1/9 (~0.111), 1 - CER (~0.889)
    # 1 exact word out of 2 words -> word_accuracy = 0.50 (NOT 1 - CER!)
    assert abs(summary.cer - (1.0 / 9.0)) < 1e-5
    assert summary.word_accuracy == 0.5
    assert summary.exact_match_accuracy == 0.5
    assert summary.word_accuracy != round(1.0 - summary.cer, 6)
    assert summary.avg_inference_time_ms == 12.5
