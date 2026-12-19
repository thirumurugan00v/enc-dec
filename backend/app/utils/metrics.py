"""Honest evaluation metrics for transliteration models.

Metrics computed on NFC-normalized Unicode codepoints:
- Character Error Rate (CER): total Levenshtein edit distance / total reference characters.
- Word-level accuracy: fraction of whitespace-delimited words matching reference words exactly.
  (Explicitly NOT computed as 1 - CER.)
- Exact-match accuracy: fraction of full samples where prediction == reference.
"""

from __future__ import annotations

import unicodedata
from dataclasses import asdict, dataclass
from typing import Sequence


def levenshtein_distance(seq_a: str, seq_b: str) -> int:
    """Compute exact Levenshtein edit distance between two strings."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    # Memory-efficient DP using two rows
    if len_b > len_a:
        seq_a, seq_b = seq_b, seq_a
        len_a, len_b = len_b, len_a

    prev = list(range(len_b + 1))
    for i in range(1, len_a + 1):
        curr = [i] + [0] * len_b
        ch_a = seq_a[i - 1]
        for j in range(1, len_b + 1):
            cost = 0 if ch_a == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + cost, # substitution
            )
        prev = curr
    return prev[len_b]


@dataclass
class EvaluationSummary:
    """Structured evaluation metrics produced from a held-out test set."""

    num_samples: int
    cer: float
    word_accuracy: float
    exact_match_accuracy: float
    total_edit_distance: int
    total_reference_chars: int
    correct_words: int
    total_reference_words: int
    exact_matches: int
    avg_inference_time_ms: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_transliteration_metrics(
    predictions: Sequence[str],
    references: Sequence[str],
    avg_inference_time_ms: float | None = None,
) -> EvaluationSummary:
    """Calculate CER, word-level accuracy, and exact-match accuracy."""
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions ({len(predictions)}) and references ({len(references)}) must have equal length."
        )
    if len(references) == 0:
        raise ValueError("Cannot compute evaluation metrics on an empty dataset.")

    total_edits = 0
    total_ref_chars = 0
    correct_words = 0
    total_ref_words = 0
    exact_matches = 0

    for raw_pred, raw_ref in zip(predictions, references):
        pred = unicodedata.normalize("NFC", raw_pred).strip()
        ref = unicodedata.normalize("NFC", raw_ref).strip()

        total_edits += levenshtein_distance(pred, ref)
        total_ref_chars += len(ref)

        if pred == ref:
            exact_matches += 1

        pred_words = pred.split()
        ref_words = ref.split()
        total_ref_words += len(ref_words)
        for idx, ref_word in enumerate(ref_words):
            if idx < len(pred_words) and pred_words[idx] == ref_word:
                correct_words += 1

    cer = (total_edits / total_ref_chars) if total_ref_chars > 0 else 0.0
    word_accuracy = (correct_words / total_ref_words) if total_ref_words > 0 else 0.0
    exact_match_accuracy = exact_matches / len(references)

    return EvaluationSummary(
        num_samples=len(references),
        cer=round(cer, 6),
        word_accuracy=round(word_accuracy, 6),
        exact_match_accuracy=round(exact_match_accuracy, 6),
        total_edit_distance=total_edits,
        total_reference_chars=total_ref_chars,
        correct_words=correct_words,
        total_reference_words=total_ref_words,
        exact_matches=exact_matches,
        avg_inference_time_ms=(
            round(avg_inference_time_ms, 4) if avg_inference_time_ms is not None else None
        ),
    )
