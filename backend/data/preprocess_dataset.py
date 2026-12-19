"""Dataset cleaning, normalization, deduplication, leakage prevention, and vocab building.

Reads real extracted files from datasets/raw/tam_extracted, inspects actual column
names and sample rows, normalizes with Unicode NFC, prevents train/val/test leakage,
and saves processed JSONL splits + vocab.json + dataset_stats.json into datasets/processed/.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.models.tokenizer import (
    CharacterTokenizer,
    normalize_source_text,
    normalize_target_text,
)
from app.utils.text import is_latin_letter, is_tamil_char
from data.dataset_utils import (
    DetectedFileInfo,
    detect_source_target_columns,
    discover_dataset_files,
    iter_raw_records,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_EXTRACTED = PROJECT_ROOT / "datasets" / "raw" / "tam_extracted"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"


def is_valid_pair(src: str, tgt: str, max_char_len: int = 120) -> bool:
    """Validate that a cleaned Romanized-to-Tamil pair is non-empty and script-valid."""
    if not src or not tgt:
        return False
    if len(src) > max_char_len or len(tgt) > max_char_len:
        return False
    has_latin = any(is_latin_letter(ch) for ch in src)
    has_tamil = any(is_tamil_char(ch) for ch in tgt)
    return has_latin and has_tamil


def load_and_clean_file(
    file_info: DetectedFileInfo,
    lowercase_source: bool = True,
    max_char_len: int = 120,
    max_records: int | None = None,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Inspect columns, load records, normalize, and filter invalid rows."""
    src_col, tgt_col, col_stats = detect_source_target_columns(
        file_info.path, fmt=file_info.format
    )
    cleaned: list[tuple[str, str]] = []
    raw_count = 0
    invalid_count = 0
    duplicate_count = 0
    seen_pairs: set[tuple[str, str]] = set()

    for record in tqdm(
        iter_raw_records(file_info.path, fmt=file_info.format, max_records=max_records),
        desc=f"Cleaning {file_info.path.name}",
        unit="rec",
    ):
        raw_count += 1
        src = normalize_source_text(record.get(src_col, ""), lowercase=lowercase_source)
        tgt = normalize_target_text(record.get(tgt_col, ""))
        if not is_valid_pair(src, tgt, max_char_len=max_char_len):
            invalid_count += 1
            continue
        pair = (src, tgt)
        if pair in seen_pairs:
            duplicate_count += 1
            continue
        seen_pairs.add(pair)
        cleaned.append(pair)

    report = {
        "file": file_info.path.name,
        "format": file_info.format,
        "split_hint": file_info.split_hint,
        "detected_source_column": src_col,
        "detected_target_column": tgt_col,
        "column_inspection": col_stats,
        "raw_records": raw_count,
        "invalid_removed": invalid_count,
        "duplicates_removed": duplicate_count,
        "clean_records": len(cleaned),
    }
    return cleaned, report


def _save_jsonl(pairs: list[tuple[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for src, tgt in pairs:
            f.write(json.dumps({"source": src, "target": tgt}, ensure_ascii=False) + "\n")


def preprocess_extracted_dataset(
    extracted_dir: Path = DEFAULT_RAW_EXTRACTED,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    max_train_samples: int | None = None,
    lowercase_source: bool = True,
    max_char_len: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Full preprocessing pipeline with strict leakage prevention."""
    extracted_dir = Path(extracted_dir)
    processed_dir = Path(processed_dir)
    if not extracted_dir.is_dir():
        raise FileNotFoundError(
            f"Extracted dataset directory not found: {extracted_dir}. "
            "Run backend/data/download_dataset.py first."
        )

    discovered = discover_dataset_files(extracted_dir)
    if not discovered:
        raise FileNotFoundError(f"No supported dataset files found inside {extracted_dir}.")

    grouped: dict[str, list[DetectedFileInfo]] = {"train": [], "valid": [], "test": [], "unknown": []}
    for info in discovered:
        grouped[info.split_hint].append(info)

    file_reports: list[dict[str, Any]] = []
    splits: dict[str, list[tuple[str, str]]] = {"train": [], "valid": [], "test": []}

    for split_name in ("train", "valid", "test"):
        for info in grouped[split_name]:
            pairs, report = load_and_clean_file(
                info,
                lowercase_source=lowercase_source,
                max_char_len=max_char_len,
            )
            file_reports.append(report)
            splits[split_name].extend(pairs)

    # If archive had no explicit train/valid/test names, split unknown files 90/5/5
    if not splits["train"] and grouped["unknown"]:
        all_unknown: list[tuple[str, str]] = []
        for info in grouped["unknown"]:
            pairs, report = load_and_clean_file(
                info,
                lowercase_source=lowercase_source,
                max_char_len=max_char_len,
            )
            file_reports.append(report)
            all_unknown.extend(pairs)
        rng = random.Random(seed)
        rng.shuffle(all_unknown)
        n = len(all_unknown)
        n_train = int(n * 0.9)
        n_valid = int(n * 0.05)
        splits["train"] = all_unknown[:n_train]
        splits["valid"] = all_unknown[n_train : n_train + n_valid]
        splits["test"] = all_unknown[n_train + n_valid :]

    # If train exists but valid or test is missing, carve out cleanly from train
    rng = random.Random(seed)
    if splits["train"] and not splits["valid"]:
        rng.shuffle(splits["train"])
        n_val = max(1, int(len(splits["train"]) * 0.05))
        splits["valid"] = splits["train"][:n_val]
        splits["train"] = splits["train"][n_val:]
    if splits["train"] and not splits["test"]:
        rng.shuffle(splits["train"])
        n_test = max(1, int(len(splits["train"]) * 0.05))
        splits["test"] = splits["train"][:n_test]
        splits["train"] = splits["train"][n_test:]

    # Deduplicate within each split after merging multiple files
    for split_name in ("train", "valid", "test"):
        seen: set[tuple[str, str]] = set()
        deduped: list[tuple[str, str]] = []
        for pair in splits[split_name]:
            if pair not in seen:
                seen.add(pair)
                deduped.append(pair)
        splits[split_name] = deduped

    # Optional subsampling of training split (after dedup, deterministic seed)
    if max_train_samples is not None and len(splits["train"]) > max_train_samples:
        rng.shuffle(splits["train"])
        splits["train"] = splits["train"][:max_train_samples]

    # Strict leakage prevention: remove any valid/test source seen in train,
    # and remove any test source seen in valid.
    train_sources = {src for src, _ in splits["train"]}
    valid_before = len(splits["valid"])
    splits["valid"] = [p for p in splits["valid"] if p[0] not in train_sources]
    valid_leak_removed = valid_before - len(splits["valid"])

    valid_sources = {src for src, _ in splits["valid"]}
    blocked_for_test = train_sources | valid_sources
    test_before = len(splits["test"])
    splits["test"] = [p for p in splits["test"] if p[0] not in blocked_for_test]
    test_leak_removed = test_before - len(splits["test"])

    if not splits["train"]:
        raise ValueError("Processed training split is empty after cleaning.")

    # Build tokenizer strictly from training split (prevents vocabulary leakage)
    tokenizer = CharacterTokenizer(lowercase_source=lowercase_source, language="ta")
    tokenizer.fit(
        (src for src, _ in splits["train"]),
        (tgt for _, tgt in splits["train"]),
    )

    # Save processed splits, vocab, and actual statistics
    processed_dir.mkdir(parents=True, exist_ok=True)
    _save_jsonl(splits["train"], processed_dir / "train.jsonl")
    _save_jsonl(splits["valid"], processed_dir / "valid.jsonl")
    _save_jsonl(splits["test"], processed_dir / "test.jsonl")
    tokenizer.save(processed_dir / "vocab.json")

    stats: dict[str, Any] = {
        "source_directory": str(extracted_dir),
        "processed_directory": str(processed_dir),
        "lowercase_source": lowercase_source,
        "max_char_len": max_char_len,
        "seed": seed,
        "counts": {
            "train": len(splits["train"]),
            "valid": len(splits["valid"]),
            "test": len(splits["test"]),
        },
        "leakage_removed": {
            "valid_vs_train": valid_leak_removed,
            "test_vs_train_and_valid": test_leak_removed,
        },
        "vocab": {
            "src_vocab_size": tokenizer.src_vocab_size,
            "tgt_vocab_size": tokenizer.tgt_vocab_size,
        },
        "sample_pairs": {
            "train": [{"source": s, "target": t} for s, t in splits["train"][:5]],
        },
        "file_reports": file_reports,
    }
    stats_path = processed_dir / "dataset_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n[OK] Preprocessing complete. Actual computed statistics:")
    print(f"     Train records: {stats['counts']['train']:,}")
    print(f"     Valid records: {stats['counts']['valid']:,} (leakage removed: {valid_leak_removed:,})")
    print(f"     Test records:  {stats['counts']['test']:,} (leakage removed: {test_leak_removed:,})")
    print(f"     Source vocab:  {tokenizer.src_vocab_size} tokens")
    print(f"     Target vocab:  {tokenizer.tgt_vocab_size} tokens")
    print(f"     Sample train pairs: {stats['sample_pairs']['train']}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess extracted Aksharantar Tamil dataset.")
    parser.add_argument("--extracted-dir", type=Path, default=DEFAULT_RAW_EXTRACTED)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--preserve-case", action="store_true")
    parser.add_argument("--max-char-len", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        preprocess_extracted_dataset(
            extracted_dir=args.extracted_dir,
            processed_dir=args.processed_dir,
            max_train_samples=args.max_train_samples,
            lowercase_source=not args.preserve_case,
            max_char_len=args.max_char_len,
            seed=args.seed,
        )
    except Exception as exc:
        print(f"[ERROR] Preprocessing failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
