"""Tests for attention extraction, manifest integrity, export_model.py, and /api/attention."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.models import (
    CharacterTokenizer,
    EncoderDecoderTransformer,
    ModelConfig,
    decode_with_attention,
    greedy_decode,
    save_model_checkpoint,
)
from app.services.model_registry import LoadedModelBundle, ModelRegistry
from data.export_model import export_model_bundle


def _make_client_with_models_dir(models_dir: Path, bundle: LoadedModelBundle | None = None) -> TestClient:
    settings = Settings(models_dir=str(models_dir), model_device="cpu")
    app = create_app(settings)
    client = TestClient(app)
    client.__enter__()
    if bundle is not None:
        app.state.model_registry.register_bundle(bundle)
    return client


def test_attention_extraction_matches_greedy_and_obeys_causal_mask(
    tiny_model_bundle: LoadedModelBundle,
) -> None:
    model = tiny_model_bundle.model
    tok = tiny_model_bundle.tokenizer
    cfg = tiny_model_bundle.config

    src_ids = tok.encode_source("vanakkam", max_len=cfg.max_seq_len)
    src = torch.tensor([src_ids], dtype=torch.long)

    normal_pred = greedy_decode(
        model, src, src_pad_id=tok.pad_id, sos_id=tok.sos_id, eos_id=tok.eos_id, max_len=12
    )[0]
    attn_pred, attns = decode_with_attention(
        model, src, src_pad_id=tok.pad_id, sos_id=tok.sos_id, eos_id=tok.eos_id, max_len=12
    )

    # Attention extraction MUST NOT change predictions
    assert attn_pred == normal_pred

    enc_attns = attns["encoder_self_attention"]
    dec_attns = attns["decoder_self_attention"]
    cross_attns = attns["cross_attention"]

    assert len(enc_attns) == cfg.num_encoder_layers
    assert len(dec_attns) == cfg.num_decoder_layers
    assert len(cross_attns) == cfg.num_decoder_layers

    src_len = len(src_ids)
    tgt_in_len = len(attn_pred) - 1 if len(attn_pred) > 1 else len(attn_pred)

    for layer_attn in enc_attns:
        assert layer_attn.shape == (cfg.n_heads, src_len, src_len)
        assert torch.allclose(layer_attn.sum(dim=-1), torch.ones(cfg.n_heads, src_len), atol=1e-4)

    for layer_attn in cross_attns:
        assert layer_attn.shape == (cfg.n_heads, tgt_in_len, src_len)
        assert torch.allclose(layer_attn.sum(dim=-1), torch.ones(cfg.n_heads, tgt_in_len), atol=1e-4)

    for layer_attn in dec_attns:
        assert layer_attn.shape == (cfg.n_heads, tgt_in_len, tgt_in_len)
        # Future positions (upper triangle excluding diagonal) must be strictly zero
        if tgt_in_len > 1:
            upper = torch.triu(layer_attn, diagonal=1)
            assert torch.allclose(upper, torch.zeros_like(upper), atol=1e-6)


def test_export_model_bundle_and_manifest_validation(
    tmp_path: Path, tiny_model_bundle: LoadedModelBundle
) -> None:
    staging = tmp_path / "staging"
    export_dir = tmp_path / "exported_models"
    staging.mkdir(parents=True)

    ckpt_path = staging / "best.pt"
    vocab_path = staging / "vocab.json"
    config_path = staging / "model_config.json"
    eval_path = staging / "evaluation.json"
    hist_path = staging / "training_history.json"

    save_model_checkpoint(tiny_model_bundle.model, ckpt_path)
    tiny_model_bundle.tokenizer.save(vocab_path)
    tiny_model_bundle.config.save(config_path)
    eval_path.write_text(
        json.dumps(
            {
                "num_samples": 1,
                "cer": 0.0,
                "word_accuracy": 1.0,
                "exact_match_accuracy": 1.0,
                "note": "synthetic test fixture only",
            }
        ),
        encoding="utf-8",
    )
    hist_path.write_text(
        json.dumps({"epochs": [1], "train_loss": [1.0], "val_loss": [0.9]}),
        encoding="utf-8",
    )

    report = export_model_bundle(
        checkpoint_path=ckpt_path,
        vocab_path=vocab_path,
        config_path=config_path,
        evaluation_path=eval_path,
        output_dir=export_dir,
        history_path=hist_path,
        model_version="1.0.0-test",
    )
    assert report["manifest_verified"] is True
    for name in ("tamil_transformer.pt", "vocab.json", "model_config.json", "evaluation.json", "manifest.json"):
        assert (export_dir / name).is_file()

    # Valid export loads cleanly in ModelRegistry
    registry = ModelRegistry(models_dir=export_dir, preferred_device="cpu")
    registry.load_all()
    assert registry.is_operational("ta") is True

    # Tampering with vocab.json MUST fail manifest checksum verification
    tampered_tok = CharacterTokenizer.load(export_dir / "vocab.json")
    tampered_tok.lowercase_source = not tampered_tok.lowercase_source
    tampered_tok.save(export_dir / "vocab.json")

    bad_registry = ModelRegistry(models_dir=export_dir, preferred_device="cpu")
    bad_registry.load_all()
    assert bad_registry.is_operational("ta") is False
    assert "checksum mismatch" in (bad_registry.get_load_error("ta") or "").lower()


def test_attention_endpoints_and_end_to_end_inputs(
    tmp_path: Path, tiny_model_bundle: LoadedModelBundle
) -> None:
    empty_dir = tmp_path / "empty"
    client = _make_client_with_models_dir(empty_dir)
    try:
        r_missing_get = client.get("/api/attention", params={"text": "vanakkam"})
        assert r_missing_get.status_code == 503
        # Error message must NOT leak absolute Windows user directory paths
        assert "C:\\" not in r_missing_get.json()["detail"]

        r_missing_post = client.post("/api/attention", json={"text": "vanakkam"})
        assert r_missing_post.status_code == 503
    finally:
        client.__exit__(None, None, None)

    client_loaded = _make_client_with_models_dir(empty_dir, bundle=tiny_model_bundle)
    try:
        r_get = client_loaded.get("/api/attention", params={"text": "vanakkam", "target_language": "ta"})
        assert r_get.status_code == 200
        body = r_get.json()
        assert body["source_tokens"][0] == "<sos>"
        assert body["source_tokens"][-1] == "<eos>"
        assert body["num_encoder_layers"] == tiny_model_bundle.config.num_encoder_layers
        assert body["num_decoder_layers"] == tiny_model_bundle.config.num_decoder_layers
        assert body["num_heads"] == tiny_model_bundle.config.n_heads
        assert len(body["cross_attention"]) == tiny_model_bundle.config.num_decoder_layers
        assert len(body["positional_encoding"]) == len(body["source_tokens"])

        r_post = client_loaded.post("/api/attention", json={"text": "nandri", "target_language": "ta"})
        assert r_post.status_code == 200

        # End-to-end inference smoke across all 6 specified test phrases
        for phrase in ("vanakkam", "nandri", "amma", "chennai", "epdi iruka", "saptiya"):
            resp = client_loaded.post(
                "/api/transliterate",
                json={"text": phrase, "target_language": "ta", "decoding_method": "beam", "beam_size": 2},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["original_text"] == phrase
            assert isinstance(data["transliterated_text"], str)
            assert data["inference_time_ms"] >= 0.0
    finally:
        client_loaded.__exit__(None, None, None)
