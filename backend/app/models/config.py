"""Configuration dataclass for the custom Encoder–Decoder Transformer.

Shared between Google Colab training and FastAPI inference to guarantee
exact architectural parity.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    """Hyperparameters defining the Encoder–Decoder Transformer architecture."""

    src_vocab_size: int
    tgt_vocab_size: int
    d_model: int = 256
    n_heads: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 128
    pad_id: int = 0
    sos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    language: str = "ta"
    architecture_version: str = "1.0.0"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate architectural invariants and parameter bounds."""
        if self.src_vocab_size < 4:
            raise ValueError(
                f"src_vocab_size must be at least 4 (special tokens), got {self.src_vocab_size}."
            )
        if self.tgt_vocab_size < 4:
            raise ValueError(
                f"tgt_vocab_size must be at least 4 (special tokens), got {self.tgt_vocab_size}."
            )
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}.")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}.")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.num_encoder_layers < 1:
            raise ValueError(
                f"num_encoder_layers must be >= 1, got {self.num_encoder_layers}."
            )
        if self.num_decoder_layers < 1:
            raise ValueError(
                f"num_decoder_layers must be >= 1, got {self.num_decoder_layers}."
            )
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")
        if self.max_seq_len < 4:
            raise ValueError(f"max_seq_len must be >= 4, got {self.max_seq_len}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        source = Path(path)
        with source.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        allowed = {field_name for field_name in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)
