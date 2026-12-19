"""Pytest fixtures and import path setup."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models import CharacterTokenizer, EncoderDecoderTransformer, ModelConfig
from app.services.model_registry import LoadedModelBundle


@pytest.fixture
def sample_tokenizer() -> CharacterTokenizer:
    tok = CharacterTokenizer(lowercase_source=True, language="ta")
    tok.fit(
        src_texts=["vanakkam", "nandri", "epdi", "iruka", "tamil", "guru", "saptiya"],
        tgt_texts=["வணக்கம்", "நன்றி", "எப்படி", "இருக்க", "தமிழ்", "குரு", "சாப்டியா"],
    )
    return tok


@pytest.fixture
def tiny_model_bundle(sample_tokenizer: CharacterTokenizer) -> LoadedModelBundle:
    import torch

    torch.manual_seed(0)
    cfg = ModelConfig(
        src_vocab_size=sample_tokenizer.src_vocab_size,
        tgt_vocab_size=sample_tokenizer.tgt_vocab_size,
        d_model=32,
        n_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=64,
        dropout=0.0,
        max_seq_len=32,
        pad_id=sample_tokenizer.pad_id,
        sos_id=sample_tokenizer.sos_id,
        eos_id=sample_tokenizer.eos_id,
        unk_id=sample_tokenizer.unk_id,
        language="ta",
    )
    model = EncoderDecoderTransformer(cfg)
    model.eval()
    return LoadedModelBundle(
        language="ta",
        model=model,
        tokenizer=sample_tokenizer,
        config=cfg,
        device=torch.device("cpu"),
        total_parameters=model.count_parameters(trainable_only=False),
        trainable_parameters=model.count_parameters(trainable_only=True),
        artifacts_dir=Path("models"),
    )
