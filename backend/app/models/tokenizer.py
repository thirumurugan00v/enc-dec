"""Character-level tokenizer with Unicode NFC normalization and vocabulary I/O."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SpecialTokens:
    """Reserved special tokens shared across source and target vocabularies."""

    PAD: str = "<pad>"
    SOS: str = "<sos>"
    EOS: str = "<eos>"
    UNK: str = "<unk>"

    PAD_ID: int = 0
    SOS_ID: int = 1
    EOS_ID: int = 2
    UNK_ID: int = 3

    def ordered(self) -> list[str]:
        return [self.PAD, self.SOS, self.EOS, self.UNK]


SPECIAL_TOKENS = SpecialTokens()


def normalize_source_text(text: str, lowercase: bool = True) -> str:
    """Normalize Romanized source text while preserving meaningful characters.

    Applies Unicode NFC normalization and collapses consecutive whitespace.
    """
    normalized = unicodedata.normalize("NFC", text)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    if lowercase:
        normalized = normalized.lower()
    return normalized


def normalize_target_text(text: str) -> str:
    """Normalize native Indic script text using Unicode NFC normalization.

    NFC ensures canonical composition of Tamil vowel signs and diacritics.
    """
    normalized = unicodedata.normalize("NFC", text)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


class CharacterTokenizer:
    """Character-level tokenizer for single- or multi-lingual transliteration.

    For multilingual models, target-language conditioning tokens (e.g. "<lang:ta>",
    "<lang:hi>") are stored in both source and target vocabularies so:
      - Encoder input: [<sos>, <lang:XX>, c1, c2, ..., <eos>]
      - Decoder input: [<lang:XX>, t1, t2, ...]
      - Decoder target: [t1, t2, ..., <eos>]
    """

    VERSION = "2.0.0"

    def __init__(
        self,
        src_char_to_id: dict[str, int] | None = None,
        tgt_char_to_id: dict[str, int] | None = None,
        lowercase_source: bool = True,
        language: str = "ta",
        languages: Sequence[str] | None = None,
    ) -> None:
        self.lowercase_source = lowercase_source
        self.language = language
        self.languages: list[str] = list(languages) if languages else []
        self.special = SPECIAL_TOKENS

        if src_char_to_id is None:
            self.src_char_to_id = {tok: i for i, tok in enumerate(self.special.ordered())}
        else:
            self.src_char_to_id = dict(src_char_to_id)
        self._validate_special_tokens(self.src_char_to_id, "source")

        if tgt_char_to_id is None:
            self.tgt_char_to_id = {tok: i for i, tok in enumerate(self.special.ordered())}
        else:
            self.tgt_char_to_id = dict(tgt_char_to_id)
        self._validate_special_tokens(self.tgt_char_to_id, "target")

        self.src_id_to_char = {idx: ch for ch, idx in self.src_char_to_id.items()}
        self.tgt_id_to_char = {idx: ch for ch, idx in self.tgt_char_to_id.items()}

    @staticmethod
    def format_lang_token(lang_code: str) -> str:
        return f"<lang:{lang_code.strip().lower()}>"

    def is_multilingual(self) -> bool:
        return bool(self.languages) or any(
            tok.startswith("<lang:") and tok.endswith(">") for tok in self.src_char_to_id
        )

    def src_lang_token_id(self, lang_code: str) -> int | None:
        return self.src_char_to_id.get(self.format_lang_token(lang_code))

    def tgt_lang_token_id(self, lang_code: str) -> int:
        tok_id = self.tgt_char_to_id.get(self.format_lang_token(lang_code))
        return tok_id if tok_id is not None else self.sos_id

    @staticmethod
    def _validate_special_tokens(vocab: dict[str, int], side: str) -> None:
        expected = {
            SPECIAL_TOKENS.PAD: SPECIAL_TOKENS.PAD_ID,
            SPECIAL_TOKENS.SOS: SPECIAL_TOKENS.SOS_ID,
            SPECIAL_TOKENS.EOS: SPECIAL_TOKENS.EOS_ID,
            SPECIAL_TOKENS.UNK: SPECIAL_TOKENS.UNK_ID,
        }
        for tok, expected_id in expected.items():
            if vocab.get(tok) != expected_id:
                raise ValueError(
                    f"Invalid {side} vocabulary: expected {tok!r} at id {expected_id}, "
                    f"got {vocab.get(tok)!r}."
                )

    @property
    def pad_id(self) -> int:
        return self.special.PAD_ID

    @property
    def sos_id(self) -> int:
        return self.special.SOS_ID

    @property
    def eos_id(self) -> int:
        return self.special.EOS_ID

    @property
    def unk_id(self) -> int:
        return self.special.UNK_ID

    @property
    def src_vocab_size(self) -> int:
        return len(self.src_char_to_id)

    @property
    def tgt_vocab_size(self) -> int:
        return len(self.tgt_char_to_id)

    def fit(
        self,
        src_texts: Iterable[str],
        tgt_texts: Iterable[str],
        min_freq: int = 1,
        languages: Sequence[str] | None = None,
    ) -> "CharacterTokenizer":
        """Build source and target character vocabularies from training texts only."""
        src_counter: Counter[str] = Counter()
        for text in src_texts:
            norm = normalize_source_text(text, lowercase=self.lowercase_source)
            src_counter.update(norm)

        tgt_counter: Counter[str] = Counter()
        for text in tgt_texts:
            norm = normalize_target_text(text)
            tgt_counter.update(norm)

        if languages is not None:
            self.languages = sorted({c.strip().lower() for c in languages})

        reserved = self.special.ordered()
        lang_tokens = [self.format_lang_token(code) for code in self.languages]
        blocked = set(reserved) | set(lang_tokens)

        src_chars = sorted(ch for ch, cnt in src_counter.items() if cnt >= min_freq and ch not in blocked)
        tgt_chars = sorted(ch for ch, cnt in tgt_counter.items() if cnt >= min_freq and ch not in blocked)

        self.src_char_to_id = {tok: i for i, tok in enumerate(reserved)}
        for tok in lang_tokens:
            self.src_char_to_id[tok] = len(self.src_char_to_id)
        for ch in src_chars:
            self.src_char_to_id[ch] = len(self.src_char_to_id)

        self.tgt_char_to_id = {tok: i for i, tok in enumerate(reserved)}
        for tok in lang_tokens:
            self.tgt_char_to_id[tok] = len(self.tgt_char_to_id)
        for ch in tgt_chars:
            self.tgt_char_to_id[ch] = len(self.tgt_char_to_id)

        self.src_id_to_char = {idx: ch for ch, idx in self.src_char_to_id.items()}
        self.tgt_id_to_char = {idx: ch for ch, idx in self.tgt_char_to_id.items()}
        return self

    def encode_source(
        self,
        text: str,
        max_len: int | None = None,
        add_sos: bool = True,
        add_eos: bool = True,
        lang_code: str | None = None,
    ) -> list[int]:
        """Encode Romanized source text into character IDs with optional language prefix."""
        norm = normalize_source_text(text, lowercase=self.lowercase_source)
        ids = [self.src_char_to_id.get(ch, self.unk_id) for ch in norm]
        lang_tok_id = self.src_lang_token_id(lang_code) if lang_code else None
        extra = int(add_sos) + int(lang_tok_id is not None) + int(add_eos)
        if max_len is not None:
            if max_len < extra:
                raise ValueError(f"max_len ({max_len}) is smaller than required prefix/suffix tokens ({extra}).")
            ids = ids[: max_len - extra]
        result: list[int] = []
        if add_sos:
            result.append(self.sos_id)
        if lang_tok_id is not None:
            result.append(lang_tok_id)
        result.extend(ids)
        if add_eos:
            result.append(self.eos_id)
        return result

    def encode_target(
        self,
        text: str,
        max_len: int | None = None,
        add_sos: bool = True,
        add_eos: bool = True,
        lang_code: str | None = None,
    ) -> list[int]:
        """Encode native-script target text into character IDs."""
        norm = normalize_target_text(text)
        ids = [self.tgt_char_to_id.get(ch, self.unk_id) for ch in norm]
        start_id = self.tgt_lang_token_id(lang_code) if (add_sos and lang_code) else self.sos_id
        extra = int(add_sos) + int(add_eos)
        if max_len is not None:
            if max_len < extra:
                raise ValueError(f"max_len ({max_len}) is smaller than required special tokens ({extra}).")
            ids = ids[: max_len - extra]
        result: list[int] = []
        if add_sos:
            result.append(start_id)
        result.extend(ids)
        if add_eos:
            result.append(self.eos_id)
        return result

    def decode_source(self, token_ids: Sequence[int], strip_special: bool = True) -> str:
        """Decode source token IDs back to text."""
        chars: list[str] = []
        for idx in token_ids:
            idx_int = int(idx)
            tok = self.src_id_to_char.get(idx_int, self.special.UNK)
            if strip_special:
                if idx_int == self.eos_id:
                    break
                if idx_int in (self.pad_id, self.sos_id, self.unk_id):
                    continue
                if tok.startswith("<lang:") and tok.endswith(">"):
                    continue
            chars.append(tok)
        return "".join(chars)

    def decode_target(self, token_ids: Sequence[int], strip_special: bool = True) -> str:
        """Decode target token IDs back to NFC-normalized native script text."""
        chars: list[str] = []
        for idx in token_ids:
            idx_int = int(idx)
            tok = self.tgt_id_to_char.get(idx_int, self.special.UNK)
            if strip_special:
                if idx_int == self.eos_id:
                    break
                if idx_int in (self.pad_id, self.sos_id, self.unk_id):
                    continue
                if tok.startswith("<lang:") and tok.endswith(">"):
                    continue
            chars.append(tok)
        return unicodedata.normalize("NFC", "".join(chars))

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.VERSION,
            "language": self.language,
            "languages": self.languages,
            "lowercase_source": self.lowercase_source,
            "special_tokens": {
                "pad": self.special.PAD,
                "sos": self.special.SOS,
                "eos": self.special.EOS,
                "unk": self.special.UNK,
                "pad_id": self.pad_id,
                "sos_id": self.sos_id,
                "eos_id": self.eos_id,
                "unk_id": self.unk_id,
            },
            "src_char_to_id": self.src_char_to_id,
            "tgt_char_to_id": self.tgt_char_to_id,
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "CharacterTokenizer":
        source = Path(path)
        with source.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "CharacterTokenizer":
        src_map = data["src_char_to_id"]
        tgt_map = data["tgt_char_to_id"]
        if not isinstance(src_map, dict) or not isinstance(tgt_map, dict):
            raise ValueError("Invalid vocab.json: src_char_to_id and tgt_char_to_id must be dicts.")
        raw_langs = data.get("languages", [])
        langs = [str(x) for x in raw_langs] if isinstance(raw_langs, list) else []
        return cls(
            src_char_to_id={str(k): int(v) for k, v in src_map.items()},
            tgt_char_to_id={str(k): int(v) for k, v in tgt_map.items()},
            lowercase_source=bool(data.get("lowercase_source", True)),
            language=str(data.get("language", "ta")),
            languages=langs,
        )
