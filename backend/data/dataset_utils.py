"""Shared dataset inspection, column detection, and PyTorch DataLoader utilities.

Never blindly assumes column names or file formats — inspects actual archive
contents and detects Romanized source vs. Tamil target fields by content analysis.
"""

from __future__ import annotations

import csv
import json
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from torch.utils.data import Dataset

# Allow running dataset scripts directly from project root or backend/
_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.models.tokenizer import CharacterTokenizer
from app.utils.text import is_latin_letter, is_tamil_char

SUPPORTED_EXTENSIONS = {".json", ".jsonl", ".tsv", ".csv", ".txt"}


@dataclass
class DetectedFileInfo:
    path: Path
    format: str
    split_hint: str  # "train", "valid", "test", or "unknown"
    size_bytes: int


def infer_split_name(file_path: Path) -> str:
    """Infer dataset split from filename conventions."""
    name = file_path.stem.lower()
    if any(token in name for token in ("train", "trn")):
        return "train"
    if any(token in name for token in ("valid", "val", "dev")):
        return "valid"
    if any(token in name for token in ("test", "tst", "eval")):
        return "test"
    return "unknown"


def detect_file_format(file_path: Path) -> str:
    """Detect tabular/JSON format by inspecting extension and first non-empty line."""
    ext = file_path.suffix.lower()
    if ext == ".jsonl":
        return "jsonl"
    if ext == ".json":
        with file_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                # If the file starts with '{' and parses as a single line dict with
                # another line following, it's JSONL (common in Aksharantar!)
                if stripped.startswith("{"):
                    try:
                        json.loads(stripped)
                        next_line = ""
                        for candidate in f:
                            if candidate.strip():
                                next_line = candidate.strip()
                                break
                        if next_line.startswith("{"):
                            return "jsonl"
                    except json.JSONDecodeError:
                        pass
                return "json"
        return "json"
    if ext == ".tsv":
        return "tsv"
    if ext == ".csv":
        return "csv"
    if ext == ".txt":
        with file_path.open("r", encoding="utf-8", errors="replace") as f:
            first_line = f.readline()
        return "tsv" if "\t" in first_line else "csv"
    return "unknown"


def discover_dataset_files(root_dir: Path) -> list[DetectedFileInfo]:
    """Recursively discover candidate data files inside an extracted directory."""
    discovered: list[DetectedFileInfo] = []
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if path.name.startswith(".") or "__MACOSX" in path.parts:
            continue
        fmt = detect_file_format(path)
        if fmt == "unknown":
            continue
        discovered.append(
            DetectedFileInfo(
                path=path,
                format=fmt,
                split_hint=infer_split_name(path),
                size_bytes=path.stat().st_size,
            )
        )
    return discovered


def iter_raw_records(
    file_path: Path,
    fmt: str | None = None,
    max_records: int | None = None,
) -> Iterator[dict[str, str]]:
    """Yield raw string-keyed dictionaries from JSONL, JSON, TSV, or CSV files."""
    detected = fmt or detect_file_format(file_path)
    count = 0

    if detected == "jsonl":
        with file_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    yield {str(k): "" if v is None else str(v) for k, v in obj.items()}
                    count += 1
                    if max_records is not None and count >= max_records:
                        return
        return

    if detected == "json":
        with file_path.open("r", encoding="utf-8", errors="replace") as f:
            payload = json.load(f)
        items: list[Any]
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            # Look for a top-level list value (e.g., {"data": [...]})
            list_values = [v for v in payload.values() if isinstance(v, list)]
            if list_values:
                items = list_values[0]
            else:
                items = [payload]
        else:
            return

        for obj in items:
            if isinstance(obj, dict):
                yield {str(k): "" if v is None else str(v) for k, v in obj.items()}
                count += 1
                if max_records is not None and count >= max_records:
                    return
        return

    if detected in ("tsv", "csv"):
        delimiter = "\t" if detected == "tsv" else ","
        with file_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            first_line = f.readline()
            if not first_line:
                return
            f.seek(0)
            parts = [p.strip() for p in first_line.strip().split(delimiter)]
            # Detect whether the first line is a header or actual data (e.g. contains Tamil)
            first_line_has_tamil = any(is_tamil_char(ch) for ch in first_line)
            if first_line_has_tamil or len(parts) < 2:
                reader = csv.reader(f, delimiter=delimiter)
                for row in reader:
                    if not row:
                        continue
                    yield {f"col_{i}": val for i, val in enumerate(row)}
                    count += 1
                    if max_records is not None and count >= max_records:
                        return
            else:
                dict_reader = csv.DictReader(f, delimiter=delimiter)
                for row in dict_reader:
                    yield {str(k): "" if v is None else str(v) for k, v in row.items() if k is not None}
                    count += 1
                    if max_records is not None and count >= max_records:
                        return
        return

    raise ValueError(f"Unsupported dataset format: {detected!r} for {file_path}")


def _char_ratios(values: list[str]) -> tuple[float, float]:
    """Return (latin_char_ratio, tamil_char_ratio) across non-empty sample values."""
    total_chars = 0
    latin_chars = 0
    tamil_chars = 0
    for val in values:
        text = unicodedata.normalize("NFC", val.strip())
        for ch in text:
            if ch.isspace():
                continue
            total_chars += 1
            if is_latin_letter(ch):
                latin_chars += 1
            elif is_tamil_char(ch):
                tamil_chars += 1
    if total_chars == 0:
        return 0.0, 0.0
    return latin_chars / total_chars, tamil_chars / total_chars


def detect_source_target_columns(
    file_path: Path,
    fmt: str | None = None,
    sample_size: int = 200,
) -> tuple[str, str, dict[str, dict[str, float]]]:
    """Inspect actual sample rows to detect Romanized source and Tamil target columns.

    Returns:
        (source_column, target_column, column_stats)
    """
    samples = list(iter_raw_records(file_path, fmt=fmt, max_records=sample_size))
    if not samples:
        raise ValueError(f"No readable records found in {file_path}.")

    columns: list[str] = []
    seen_cols: set[str] = set()
    for rec in samples:
        for key in rec:
            if key not in seen_cols:
                seen_cols.add(key)
                columns.append(key)

    stats: dict[str, dict[str, float]] = {}
    for col in columns:
        vals = [rec.get(col, "") for rec in samples if rec.get(col, "").strip()]
        latin_ratio, tamil_ratio = _char_ratios(vals)
        stats[col] = {
            "non_empty_ratio": round(len(vals) / len(samples), 4),
            "latin_ratio": round(latin_ratio, 4),
            "tamil_ratio": round(tamil_ratio, 4),
        }

    # Prefer known Aksharantar/Indic key hints only when content ratios confirm them
    src_hints = ("english word", "english", "roman", "source", "src", "input", "latin")
    tgt_hints = ("native word", "native", "tamil", "target", "tgt", "output", "indic")

    def pick_best(
        ratio_key: str,
        opposite_key: str,
        hints: tuple[str, ...],
    ) -> str | None:
        candidates = [
            col for col, st in stats.items()
            if st[ratio_key] >= 0.5 and st[opposite_key] < 0.2 and st["non_empty_ratio"] >= 0.5
        ]
        if not candidates:
            return None
        hinted = [
            col for col in candidates
            if any(h in col.lower() for h in hints)
        ]
        pool = hinted if hinted else candidates
        return max(pool, key=lambda c: (stats[c][ratio_key], stats[c]["non_empty_ratio"]))

    src_col = pick_best("latin_ratio", "tamil_ratio", src_hints)
    tgt_col = pick_best("tamil_ratio", "latin_ratio", tgt_hints)

    if src_col is None or tgt_col is None or src_col == tgt_col:
        raise ValueError(
            f"Could not reliably detect Romanized source and Tamil target columns in {file_path}. "
            f"Inspected column statistics: {stats}"
        )

    return src_col, tgt_col, stats


class TransliterationDataset(Dataset[tuple[list[int], list[int]]]):
    """PyTorch Dataset returning encoded (src_ids, tgt_ids) pairs."""

    def __init__(
        self,
        pairs: list[tuple[str, str]],
        tokenizer: CharacterTokenizer,
        max_seq_len: int = 128,
    ) -> None:
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        src_text, tgt_text = self.pairs[idx]
        src_ids = self.tokenizer.encode_source(
            src_text, max_len=self.max_seq_len, add_sos=True, add_eos=True
        )
        tgt_ids = self.tokenizer.encode_target(
            tgt_text, max_len=self.max_seq_len, add_sos=True, add_eos=True
        )
        return src_ids, tgt_ids


def make_collate_fn(pad_id: int = 0):
    """Create a dynamic padding collate function for PyTorch DataLoader.

    Pads each batch only to the longest sequence in that batch (not global max_seq_len).
    """

    def collate_fn(batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        src_seqs, tgt_seqs = zip(*batch)
        max_src = max(len(s) for s in src_seqs)
        max_tgt = max(len(t) for t in tgt_seqs)

        src_tensor = torch.full((len(batch), max_src), fill_value=pad_id, dtype=torch.long)
        tgt_tensor = torch.full((len(batch), max_tgt), fill_value=pad_id, dtype=torch.long)

        for i, (src_seq, tgt_seq) in enumerate(zip(src_seqs, tgt_seqs)):
            src_tensor[i, : len(src_seq)] = torch.tensor(src_seq, dtype=torch.long)
            tgt_tensor[i, : len(tgt_seq)] = torch.tensor(tgt_seq, dtype=torch.long)

        return src_tensor, tgt_tensor

    return collate_fn
