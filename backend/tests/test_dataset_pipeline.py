"""Unit tests for dataset extraction, column detection, preprocessing, and leakage checks."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from data.dataset_utils import detect_source_target_columns, discover_dataset_files
from data.download_dataset import safe_extract_zip, verify_zip_archive
from data.preprocess_dataset import preprocess_extracted_dataset


def _make_sample_archive(zip_path: Path) -> None:
    train_rows = [
        {"english word": "vanakkam", "native word": "வணக்கம்"},
        {"english word": "vanakkam", "native word": "வணக்கம்"},  # duplicate
        {"english word": "nandri", "native word": "நன்றி"},
        {"english word": "", "native word": "காலி"},  # invalid
        {"english word": "epdi", "native word": "எப்படி"},
    ]
    valid_rows = [
        {"english word": "vanakkam", "native word": "வணக்கம்"},  # leakage with train
        {"english word": "iruka", "native word": "இருக்க"},
    ]
    test_rows = [
        {"english word": "iruka", "native word": "இருக்க"},  # leakage with valid
        {"english word": "tamil", "native word": "தமிழ்"},
    ]
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "tam_train.json",
            "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows),
        )
        zf.writestr(
            "tam_valid.json",
            "\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows),
        )
        zf.writestr(
            "tam_test.json",
            "\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows),
        )


def test_zip_verification_and_safe_extraction(tmp_path: Path) -> None:
    zip_path = tmp_path / "tam.zip"
    extract_dir = tmp_path / "extracted"
    _make_sample_archive(zip_path)

    assert verify_zip_archive(zip_path) is True
    safe_extract_zip(zip_path, extract_dir)
    discovered = discover_dataset_files(extract_dir)
    assert len(discovered) == 3
    # JSONL-inside-.json should be accurately detected as jsonl
    assert all(info.format == "jsonl" for info in discovered)
    hints = {info.split_hint for info in discovered}
    assert hints == {"train", "valid", "test"}


def test_column_detection_and_leakage_prevention(tmp_path: Path) -> None:
    zip_path = tmp_path / "tam.zip"
    extract_dir = tmp_path / "extracted"
    processed_dir = tmp_path / "processed"
    _make_sample_archive(zip_path)
    safe_extract_zip(zip_path, extract_dir)

    src_col, tgt_col, stats = detect_source_target_columns(extract_dir / "tam_train.json")
    assert src_col == "english word"
    assert tgt_col == "native word"
    assert stats[src_col]["latin_ratio"] > 0.9
    assert stats[tgt_col]["tamil_ratio"] > 0.9

    summary = preprocess_extracted_dataset(extract_dir, processed_dir)
    assert summary["counts"]["train"] == 3
    assert summary["counts"]["valid"] == 1
    assert summary["counts"]["test"] == 1
    assert summary["leakage_removed"]["valid_vs_train"] == 1
    assert summary["leakage_removed"]["test_vs_train_and_valid"] == 1
    assert (processed_dir / "train.jsonl").is_file()
    assert (processed_dir / "vocab.json").is_file()
    assert (processed_dir / "dataset_stats.json").is_file()
