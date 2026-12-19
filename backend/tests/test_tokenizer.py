"""Unit tests for the character-level tokenizer and dynamic padding."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest
import torch

from app.models import CharacterTokenizer, normalize_source_text, normalize_target_text
from data.dataset_utils import TransliterationDataset, make_collate_fn


def test_special_tokens_and_roundtrip(sample_tokenizer: CharacterTokenizer) -> None:
    assert sample_tokenizer.pad_id == 0
    assert sample_tokenizer.sos_id == 1
    assert sample_tokenizer.eos_id == 2
    assert sample_tokenizer.unk_id == 3

    src_ids = sample_tokenizer.encode_source("vanakkam")
    assert src_ids[0] == sample_tokenizer.sos_id
    assert src_ids[-1] == sample_tokenizer.eos_id
    assert sample_tokenizer.decode_source(src_ids) == "vanakkam"

    tgt_ids = sample_tokenizer.encode_target("வணக்கம்")
    assert tgt_ids[0] == sample_tokenizer.sos_id
    assert tgt_ids[-1] == sample_tokenizer.eos_id
    decoded = sample_tokenizer.decode_target(tgt_ids)
    assert decoded == unicodedata.normalize("NFC", "வணக்கம்")


def test_unicode_nfc_normalization() -> None:
    # Decomposed Tamil vowel sign (ெ + ா) should normalize to NFC (ொ)
    decomposed = "க\u0bc6\u0bbe"
    normalized = normalize_target_text(decomposed)
    assert normalized == unicodedata.normalize("NFC", decomposed)
    assert normalize_source_text("  VaNaKkam   ") == "vanakkam"


def test_unknown_characters_map_to_unk(sample_tokenizer: CharacterTokenizer) -> None:
    ids = sample_tokenizer.encode_source("z$")
    assert sample_tokenizer.unk_id in ids
    # decode_source strips UNK by default
    assert sample_tokenizer.decode_source(ids) == ""


def test_truncation_respects_max_len(sample_tokenizer: CharacterTokenizer) -> None:
    ids = sample_tokenizer.encode_source("vanakkam", max_len=5, add_sos=True, add_eos=True)
    assert len(ids) == 5
    assert ids[0] == sample_tokenizer.sos_id
    assert ids[-1] == sample_tokenizer.eos_id


def test_vocab_save_and_load(sample_tokenizer: CharacterTokenizer, tmp_path: Path) -> None:
    vocab_file = tmp_path / "vocab.json"
    sample_tokenizer.save(vocab_file)
    reloaded = CharacterTokenizer.load(vocab_file)
    assert reloaded.src_char_to_id == sample_tokenizer.src_char_to_id
    assert reloaded.tgt_char_to_id == sample_tokenizer.tgt_char_to_id
    assert reloaded.lowercase_source == sample_tokenizer.lowercase_source
    assert reloaded.language == sample_tokenizer.language


def test_dynamic_padding_collate_fn(sample_tokenizer: CharacterTokenizer) -> None:
    pairs = [("a", "அ"), ("vanakkam", "வணக்கம்")]
    ds = TransliterationDataset(pairs, sample_tokenizer, max_seq_len=32)
    collate_fn = make_collate_fn(pad_id=sample_tokenizer.pad_id)
    src_batch, tgt_batch = collate_fn([ds[0], ds[1]])

    assert src_batch.dtype == torch.long
    assert tgt_batch.dtype == torch.long
    # Dynamic padding sizes to longest sample in batch, NOT max_seq_len=32
    assert src_batch.shape == (2, len("vanakkam") + 2)
    assert tgt_batch.shape == (2, len(unicodedata.normalize("NFC", "வணக்கம்")) + 2)
    assert int(src_batch[0, -1]) == sample_tokenizer.pad_id
