"""Streaming multilingual Aksharantar dataset downloader, preprocessor & DataLoader.

Streams records directly out of each ZIP archive without writing huge uncompressed
JSONL files to disk — ideal for constrained disk environments.
"""

from __future__ import annotations

import csv
import io
import json
import random
import sys
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models.tokenizer import (
    CharacterTokenizer,
    normalize_source_text,
    normalize_target_text,
)
from app.utils.text import is_latin_letter
from training.config import (
    MULTILINGUAL_SPECS,
    PROCESSED_DIR,
    RAW_DIR,
    LanguageDatasetSpec,
    is_in_script,
)


def _infer_split(member_name: str) -> str:
    stem = Path(member_name).stem.lower()
    if "train" in stem or "trn" in stem:
        return "train"
    if "valid" in stem or "val" in stem or "dev" in stem:
        return "valid"
    if "test" in stem or "tst" in stem:
        return "test"
    return "unknown"


def _detect_columns_in_samples(
    samples: list[dict[str, str]], spec: LanguageDatasetSpec
) -> tuple[str, str]:
    if not samples:
        raise ValueError(f"No sample rows found for {spec.code}.")
    cols = list(dict.fromkeys(k for r in samples for k in r))
    stats: dict[str, tuple[float, float]] = {}
    for col in cols:
        total = 0
        lat = 0
        nat = 0
        for rec in samples:
            val = unicodedata.normalize("NFC", rec.get(col, "").strip())
            for ch in val:
                if ch.isspace():
                    continue
                total += 1
                if is_latin_letter(ch):
                    lat += 1
                elif is_in_script(ch, spec):
                    nat += 1
        stats[col] = (lat / total if total else 0.0, nat / total if total else 0.0)

    src_candidates = [c for c, (lat, nat) in stats.items() if lat >= 0.5 and nat < 0.2]
    tgt_candidates = [c for c, (lat, nat) in stats.items() if nat >= 0.5 and lat < 0.2]
    if not src_candidates or not tgt_candidates:
        raise ValueError(
            f"Could not detect Romanized/native columns for {spec.name} ({spec.code}). Stats={stats}"
        )

    src_col = max(src_candidates, key=lambda c: stats[c][0])
    tgt_col = max(tgt_candidates, key=lambda c: stats[c][1])
    return src_col, tgt_col


def _stream_zip_member(zf: zipfile.ZipFile, member_name: str):
    ext = Path(member_name).suffix.lower()
    with zf.open(member_name, "r") as raw:
        text_stream = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
        if ext in (".json", ".jsonl"):
            first = text_stream.readline()
            if not first:
                return
            first_stripped = first.strip()
            if first_stripped.startswith("{"):
                # Aksharantar stores JSONL inside .json files
                try:
                    obj = json.loads(first_stripped)
                    if isinstance(obj, dict):
                        yield {str(k): "" if v is None else str(v) for k, v in obj.items()}
                except json.JSONDecodeError:
                    pass
                for line in text_stream:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict):
                            yield {str(k): "" if v is None else str(v) for k, v in obj.items()}
                    except json.JSONDecodeError:
                        continue
                return
            # Full JSON array/object fallback
            rest = text_stream.read()
            payload = json.loads(first + rest)
            items = payload if isinstance(payload, list) else next(
                (v for v in payload.values() if isinstance(v, list)), [payload]
            )
            for obj in items:
                if isinstance(obj, dict):
                    yield {str(k): "" if v is None else str(v) for k, v in obj.items()}
            return

        if ext in (".tsv", ".csv", ".txt"):
            delim = "\t" if ext == ".tsv" else ","
            reader = csv.DictReader(text_stream, delimiter=delim)
            for row in reader:
                if row:
                    yield {str(k): "" if v is None else str(v) for k, v in row.items() if k is not None}


def _download_zip(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".zip.part")
    try:
        with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            with part.open("wb") as out, tqdm(
                total=total or None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Download {dest.name}",
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        out.write(chunk)
                        pbar.update(len(chunk))
        part.replace(dest)
    except Exception:
        part.unlink(missing_ok=True)
        raise


def _verify_zip(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return len(zf.namelist()) > 0
    except Exception:
        return False


def _save_jsonl(pairs: list[tuple[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for src, tgt in pairs:
            f.write(json.dumps({"source": src, "target": tgt}, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            pairs.append((obj["source"], obj["target"]))
    return pairs


def _reservoir_add(
    bucket: list[tuple[str, str]],
    item: tuple[str, str],
    seen_count: int,
    cap: int,
    rng: random.Random,
) -> None:
    """Memory-bounded uniform reservoir sampling for large splits."""
    if len(bucket) < cap:
        bucket.append(item)
    else:
        j = rng.randint(0, seen_count - 1)
        if j < cap:
            bucket[j] = item


def prepare_language_dataset(
    spec: LanguageDatasetSpec,
    max_train: int = 15000,
    max_valid: int = 800,
    max_test: int = 800,
    max_char_len: int = 58,
    seed: int = 42,
    keep_raw_zip: bool = False,
) -> dict[str, Any]:
    """Download, inspect, clean, deduplicate, prevent leakage, and cache one language."""
    lang_out_dir = PROCESSED_DIR / spec.code
    stats_file = lang_out_dir / "stats.json"
    train_file = lang_out_dir / "train.jsonl"
    valid_file = lang_out_dir / "valid.jsonl"
    test_file = lang_out_dir / "test.jsonl"

    # Skip re-downloading if already cached with sufficient records
    if all(p.is_file() for p in (stats_file, train_file, valid_file, test_file)):
        with stats_file.open("r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("counts", {}).get("train", 0) >= min(max_train, 5000):
            print(
                f"[CACHE] {spec.name} ({spec.code}): "
                f"train={cached['counts']['train']:,}, valid={cached['counts']['valid']:,}, test={cached['counts']['test']:,}"
            )
            return cached

    zip_path = RAW_DIR / f"{spec.aksharantar_code}.zip"
    if not _verify_zip(zip_path):
        print(f"\n[DOWNLOAD] {spec.name} ({spec.code}) <- {spec.url}")
        _download_zip(spec.url, zip_path)
        if not _verify_zip(zip_path):
            raise zipfile.BadZipFile(f"Corrupted ZIP archive for {spec.name}: {zip_path}")

    rng = random.Random(seed)
    splits: dict[str, list[tuple[str, str]]] = {"train": [], "valid": [], "test": []}
    raw_counts: dict[str, int] = defaultdict(int)
    valid_seen: dict[str, int] = defaultdict(int)
    detected_meta: list[dict[str, Any]] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m for m in sorted(zf.namelist())
            if not m.endswith("/")
            and "__MACOSX" not in m
            and Path(m).suffix.lower() in (".json", ".jsonl", ".tsv", ".csv", ".txt")
        ]
        if not members:
            raise FileNotFoundError(f"No readable dataset files inside {zip_path.name}")

        # Cap raw scan to 4x reservoir size so huge archives process super fast
        scan_caps = {
            "train": max_train * 12,
            "valid": max_valid * 5,
            "test": max_test * 5,
        }
        reservoir_caps = {
            "train": max_train,
            "valid": max_valid,
            "test": max_test,
        }

        for member in members:
            split_name = _infer_split(member)
            if split_name not in splits:
                split_name = "train"

            stream = _stream_zip_member(zf, member)
            samples: list[dict[str, str]] = []
            for _ in range(150):
                try:
                    samples.append(next(stream))
                except StopIteration:
                    break
            if not samples:
                continue

            src_col, tgt_col = _detect_columns_in_samples(samples, spec)
            detected_meta.append(
                {
                    "member": member,
                    "split": split_name,
                    "src_col": src_col,
                    "tgt_col": tgt_col,
                }
            )

            seen_pairs: set[tuple[str, str]] = set()
            cap = reservoir_caps[split_name]
            scan_limit = scan_caps[split_name]

            def process_record(rec: dict[str, str]) -> None:
                raw_counts[split_name] += 1
                src = normalize_source_text(rec.get(src_col, ""), lowercase=True)
                tgt = normalize_target_text(rec.get(tgt_col, ""))
                if not src or not tgt:
                    return
                if len(src) > max_char_len or len(tgt) > max_char_len:
                    return
                if not any(is_latin_letter(c) for c in src):
                    return
                if not any(is_in_script(c, spec) for c in tgt):
                    return
                pair = (src, tgt)
                if pair in seen_pairs:
                    return
                seen_pairs.add(pair)
                valid_seen[split_name] += 1
                _reservoir_add(splits[split_name], pair, valid_seen[split_name], cap, rng)

            for rec in samples:
                process_record(rec)
            for rec in stream:
                process_record(rec)
                if raw_counts[split_name] >= scan_limit:
                    break

    # If valid/test split missing from archive, carve from train
    if splits["train"] and not splits["valid"]:
        rng.shuffle(splits["train"])
        n_v = min(max_valid, max(100, len(splits["train"]) // 15))
        splits["valid"] = splits["train"][:n_v]
        splits["train"] = splits["train"][n_v:]
    if splits["train"] and not splits["test"]:
        rng.shuffle(splits["train"])
        n_t = min(max_test, max(100, len(splits["train"]) // 15))
        splits["test"] = splits["train"][:n_t]
        splits["train"] = splits["train"][n_t:]

    # Strict leakage prevention (remove any val/test source seen in train)
    train_srcs = {s for s, _ in splits["train"]}
    val_before = len(splits["valid"])
    splits["valid"] = [p for p in splits["valid"] if p[0] not in train_srcs]
    val_leaked = val_before - len(splits["valid"])

    val_srcs = {s for s, _ in splits["valid"]}
    test_before = len(splits["test"])
    splits["test"] = [p for p in splits["test"] if p[0] not in (train_srcs | val_srcs)]
    test_leaked = test_before - len(splits["test"])

    # Persist compact processed JSONL
    _save_jsonl(splits["train"], train_file)
    _save_jsonl(splits["valid"], valid_file)
    _save_jsonl(splits["test"], test_file)

    stats = {
        "code": spec.code,
        "name": spec.name,
        "native_name": spec.native_name,
        "script": spec.script,
        "source_url": spec.url,
        "files_inspected": detected_meta,
        "raw_records_scanned": dict(raw_counts),
        "counts": {k: len(v) for k, v in splits.items()},
        "leakage_removed": {
            "valid_vs_train": val_leaked,
            "test_vs_train_and_valid": test_leaked,
        },
        "sample_pairs": [{"source": s, "target": t} for s, t in splits["train"][:3]],
    }
    with stats_file.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # Free disk space if configured (ignore transient Windows/OneDrive file locks)
    if not keep_raw_zip and zip_path.exists():
        try:
            zip_path.unlink(missing_ok=True)
        except OSError as exc:
            print(f"[WARN] Could not remove {zip_path.name} immediately (locked): {exc}")

    print(
        f"[OK] {spec.name} ({spec.code}): "
        f"train={stats['counts']['train']:,} | valid={stats['counts']['valid']:,} | "
        f"test={stats['counts']['test']:,} | sample={stats['sample_pairs'][:1]}"
    )
    return stats


def load_all_languages(
    specs: tuple[LanguageDatasetSpec, ...] = MULTILINGUAL_SPECS,
    max_train_per_lang: int = 15000,
    max_valid_per_lang: int = 800,
    max_test_per_lang: int = 800,
    max_char_len: int = 58,
    seed: int = 42,
    keep_raw_zip: bool = False,
) -> tuple[
    dict[str, list[tuple[str, str]]],
    dict[str, list[tuple[str, str]]],
    dict[str, list[tuple[str, str]]],
    dict[str, dict[str, Any]],
]:
    """Download/prepare all compatible languages and load splits into memory."""
    train_by_lang: dict[str, list[tuple[str, str]]] = {}
    valid_by_lang: dict[str, list[tuple[str, str]]] = {}
    test_by_lang: dict[str, list[tuple[str, str]]] = {}
    all_stats: dict[str, dict[str, Any]] = {}

    for spec in specs:
        try:
            st = prepare_language_dataset(
                spec=spec,
                max_train=max_train_per_lang,
                max_valid=max_valid_per_lang,
                max_test=max_test_per_lang,
                max_char_len=max_char_len,
                seed=seed,
                keep_raw_zip=keep_raw_zip,
            )
            lang_dir = PROCESSED_DIR / spec.code
            tr = _load_jsonl(lang_dir / "train.jsonl")
            va = _load_jsonl(lang_dir / "valid.jsonl")
            te = _load_jsonl(lang_dir / "test.jsonl")
            if tr and va and te:
                train_by_lang[spec.code] = tr
                valid_by_lang[spec.code] = va
                test_by_lang[spec.code] = te
                all_stats[spec.code] = st
            else:
                print(f"[WARN] Skipping {spec.code}: one or more splits are empty.")
        except Exception as exc:
            print(f"[ERROR] Failed to prepare {spec.name} ({spec.code}): {exc}")

    return train_by_lang, valid_by_lang, test_by_lang, all_stats


class MultilingualTransliterationDataset(Dataset[tuple[list[int], list[int]]]):
    """Dataset returning language-conditioned (src_ids, tgt_ids) sequences."""

    def __init__(
        self,
        items: list[tuple[str, str, str]],  # (lang_code, src_text, tgt_text)
        tokenizer: CharacterTokenizer,
        max_seq_len: int = 64,
    ) -> None:
        self.items = items
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        lang_code, src_text, tgt_text = self.items[idx]
        src_ids = self.tokenizer.encode_source(
            src_text,
            max_len=self.max_seq_len,
            add_sos=True,
            add_eos=True,
            lang_code=lang_code,
        )
        tgt_ids = self.tokenizer.encode_target(
            tgt_text,
            max_len=self.max_seq_len,
            add_sos=True,
            add_eos=True,
            lang_code=lang_code,
        )
        return src_ids, tgt_ids


def build_language_balanced_items(
    pairs_by_lang: dict[str, list[tuple[str, str]]],
    seed: int = 42,
) -> list[tuple[str, str, str]]:
    """Temperature-balanced interleaving so smaller languages are not drowned out."""
    rng = random.Random(seed)
    items: list[tuple[str, str, str]] = []
    if not pairs_by_lang:
        return items
    target_per_lang = max(len(v) for v in pairs_by_lang.values())
    for lang_code, pairs in pairs_by_lang.items():
        if len(pairs) >= target_per_lang:
            chosen = list(pairs)
        else:
            # Upsample gently using alpha=0.5 temperature balance
            alpha = 0.5
            desired = int(round(len(pairs) ** alpha * (target_per_lang ** (1 - alpha))))
            chosen = list(pairs)
            while len(chosen) < desired:
                chosen.extend(rng.sample(pairs, k=min(len(pairs), desired - len(chosen))))
        for src, tgt in chosen:
            items.append((lang_code, src, tgt))
    rng.shuffle(items)
    return items


def make_collate_fn(pad_id: int = 0):
    def collate_fn(batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        srcs, tgts = zip(*batch)
        max_s = max(len(s) for s in srcs)
        max_t = max(len(t) for t in tgts)
        src_t = torch.full((len(batch), max_s), fill_value=pad_id, dtype=torch.long)
        tgt_t = torch.full((len(batch), max_t), fill_value=pad_id, dtype=torch.long)
        for i, (s, t) in enumerate(zip(srcs, tgts)):
            src_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            tgt_t[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        return src_t, tgt_t

    return collate_fn
