"""Unit tests for multilingual conditioning, ModelRegistry multilingual loading, and tokenizer v2."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.models import (
    CharacterTokenizer,
    EncoderDecoderTransformer,
    ModelConfig,
    save_model_checkpoint,
)
from app.models.manifest import compute_sha256
from app.services.model_registry import ModelRegistry
from app.services.transliteration_service import TransliterationService


def test_multilingual_tokenizer_language_conditioning() -> None:
    tok = CharacterTokenizer(lowercase_source=True, language="multilingual", languages=["ta", "hi", "te"])
    tok.fit(
        src_texts=["vanakkam", "namaste", "namaskaram"],
        tgt_texts=["வணக்கம்", "नमस्ते", "నమస్కారం"],
        languages=["ta", "hi", "te"],
    )
    assert tok.is_multilingual() is True
    assert tok.src_lang_token_id("ta") is not None
    assert tok.src_lang_token_id("hi") is not None
    assert tok.src_lang_token_id("te") is not None

    src_ta = tok.encode_source("vanakkam", lang_code="ta")
    assert src_ta[0] == tok.sos_id
    assert src_ta[1] == tok.src_lang_token_id("ta")
    assert src_ta[-1] == tok.eos_id
    assert tok.decode_source(src_ta) == "vanakkam"

    tgt_hi = tok.encode_target("नमस्ते", lang_code="hi")
    assert tgt_hi[0] == tok.tgt_lang_token_id("hi")
    assert tgt_hi[-1] == tok.eos_id
    assert tok.decode_target(tgt_hi) == "नमस्ते"


def test_model_registry_loads_multilingual_bundle_and_serves_all_languages(tmp_path: Path) -> None:
    tok = CharacterTokenizer(lowercase_source=True, language="multilingual", languages=["ta", "hi"])
    tok.fit(
        src_texts=["vanakkam", "namaste"],
        tgt_texts=["வணக்கம்", "नमस्ते"],
        languages=["ta", "hi"],
    )
    cfg = ModelConfig(
        src_vocab_size=tok.src_vocab_size,
        tgt_vocab_size=tok.tgt_vocab_size,
        d_model=32,
        n_heads=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        d_ff=64,
        dropout=0.0,
        max_seq_len=24,
        language="multilingual",
    )
    torch.manual_seed(0)
    model = EncoderDecoderTransformer(cfg)

    model_path = tmp_path / "multilingual_transformer.pt"
    vocab_path = tmp_path / "vocab.json"
    cfg_path = tmp_path / "model_config.json"
    langs_path = tmp_path / "languages.json"
    eval_path = tmp_path / "evaluation.json"
    manifest_path = tmp_path / "model_manifest.json"

    save_model_checkpoint(model, model_path)
    tok.save(vocab_path)
    cfg.save(cfg_path)
    langs_path.write_text(
        json.dumps({"operational_languages": ["hi", "ta"], "multilingual": True}),
        encoding="utf-8",
    )
    eval_path.write_text(
        json.dumps({"cer": 0.25, "exact_match_accuracy": 0.5, "word_accuracy": 0.5}),
        encoding="utf-8",
    )
    artifacts = {
        p.name: {"size_bytes": p.stat().st_size, "sha256": compute_sha256(p)}
        for p in (model_path, vocab_path, cfg_path, langs_path, eval_path)
    }
    manifest_path.write_text(
        json.dumps({"schema_version": "2.0", "artifacts": artifacts}),
        encoding="utf-8",
    )

    registry = ModelRegistry(models_dir=tmp_path, preferred_device="cpu")
    registry.load_all()
    assert registry.is_multilingual() is True
    assert registry.operational_languages() == ["hi", "ta"]

    service = TransliterationService(registry=registry)
    res_ta = service.transliterate("vanakkam", target_language="ta", decoding_method="greedy")
    res_hi = service.transliterate("namaste", target_language="hi", decoding_method="greedy")
    assert res_ta.target_language == "ta"
    assert res_hi.target_language == "hi"

    attn = service.extract_attention("vanakkam", target_language="ta")
    assert attn.source_tokens[1] == "<lang:ta>"
    assert attn.target_tokens[0] == "<lang:ta>"
