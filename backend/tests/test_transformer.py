"""Unit tests for custom Encoder–Decoder Transformer, masks, checkpoints, and decoding."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.models import (
    CharacterTokenizer,
    EncoderDecoderTransformer,
    ModelConfig,
    PositionalEncoding,
    beam_search_decode,
    create_causal_mask,
    create_src_padding_mask,
    create_tgt_mask,
    greedy_decode,
    load_model_checkpoint,
    save_model_checkpoint,
)


def test_model_config_validation() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(src_vocab_size=20, tgt_vocab_size=20, d_model=30, n_heads=4)
    with pytest.raises(ValueError, match="at least 4"):
        ModelConfig(src_vocab_size=2, tgt_vocab_size=20)
    with pytest.raises(ValueError, match="dropout"):
        ModelConfig(src_vocab_size=20, tgt_vocab_size=20, dropout=1.0)


def test_positional_encoding_shape_and_values() -> None:
    pe = PositionalEncoding(d_model=16, max_seq_len=20, dropout=0.0)
    x = torch.zeros(2, 10, 16)
    out = pe(x)
    assert out.shape == (2, 10, 16)
    assert torch.isfinite(out).all()
    # Position 0 sin values = 0, cos values = 1
    assert torch.allclose(out[0, 0, 0::2], torch.zeros(8), atol=1e-5)
    assert torch.allclose(out[0, 0, 1::2], torch.ones(8), atol=1e-5)


def test_attention_masks() -> None:
    src = torch.tensor([[1, 4, 2, 0, 0], [1, 5, 6, 7, 2]])
    src_mask = create_src_padding_mask(src, pad_id=0)
    assert src_mask.shape == (2, 1, 1, 5)
    assert src_mask[0, 0, 0].tolist() == [True, True, True, False, False]
    assert src_mask[1, 0, 0].tolist() == [True, True, True, True, True]

    causal = create_causal_mask(4)
    assert causal.shape == (1, 1, 4, 4)
    assert causal[0, 0, 0].tolist() == [True, False, False, False]
    assert causal[0, 0, 3].tolist() == [True, True, True, True]

    tgt = torch.tensor([[1, 4, 2, 0]])
    tgt_mask = create_tgt_mask(tgt, pad_id=0)
    assert tgt_mask.shape == (1, 1, 4, 4)
    assert tgt_mask[0, 0, 2, 3].item() is False
    assert tgt_mask[0, 0, 3, 3].item() is False


def test_transformer_forward_and_backward() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        src_vocab_size=24,
        tgt_vocab_size=30,
        d_model=32,
        n_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=64,
        dropout=0.1,
        max_seq_len=32,
    )
    model = EncoderDecoderTransformer(cfg)
    src = torch.tensor([[1, 5, 6, 2, 0], [1, 7, 8, 9, 2]])
    tgt_in = torch.tensor([[1, 10, 11, 0], [1, 12, 13, 14]])
    logits = model(src, tgt_in)
    assert logits.shape == (2, 4, 30)
    assert torch.isfinite(logits).all()

    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=cfg.pad_id)
    tgt_out = torch.tensor([[10, 11, 2, 0], [12, 13, 14, 2]])
    loss = loss_fn(logits.reshape(-1, cfg.tgt_vocab_size), tgt_out.reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.src_embedding.weight.grad is not None


def test_checkpoint_save_and_load_exact_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(
        src_vocab_size=18,
        tgt_vocab_size=22,
        d_model=32,
        n_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=64,
        dropout=0.0,
        max_seq_len=24,
    )
    model = EncoderDecoderTransformer(cfg)
    model.eval()
    src = torch.tensor([[1, 4, 5, 2]])
    tgt = torch.tensor([[1, 6, 7]])
    with torch.inference_mode():
        orig_logits = model(src, tgt)

    ckpt_path = tmp_path / "tamil_transformer.pt"
    cfg_path = tmp_path / "model_config.json"
    save_model_checkpoint(model, ckpt_path)
    cfg.save(cfg_path)

    loaded_cfg = ModelConfig.load(cfg_path)
    loaded_model = load_model_checkpoint(ckpt_path, loaded_cfg, device="cpu")
    with torch.inference_mode():
        loaded_logits = loaded_model(src, tgt)

    assert torch.allclose(orig_logits, loaded_logits, atol=1e-6)


def test_greedy_and_beam_search_decoding(sample_tokenizer: CharacterTokenizer) -> None:
    torch.manual_seed(123)
    cfg = ModelConfig(
        src_vocab_size=sample_tokenizer.src_vocab_size,
        tgt_vocab_size=sample_tokenizer.tgt_vocab_size,
        d_model=32,
        n_heads=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        d_ff=64,
        dropout=0.0,
        max_seq_len=20,
    )
    model = EncoderDecoderTransformer(cfg)
    model.eval()

    src_1 = sample_tokenizer.encode_source("vanakkam", max_len=20)
    src_2 = sample_tokenizer.encode_source("guru", max_len=20)
    max_len = max(len(src_1), len(src_2))
    src_batch = torch.full((2, max_len), fill_value=sample_tokenizer.pad_id, dtype=torch.long)
    src_batch[0, : len(src_1)] = torch.tensor(src_1)
    src_batch[1, : len(src_2)] = torch.tensor(src_2)

    greedy_out = greedy_decode(
        model, src_batch, src_pad_id=0, sos_id=1, eos_id=2, max_len=10, device="cpu"
    )
    beam_out = beam_search_decode(
        model, src_batch, src_pad_id=0, sos_id=1, eos_id=2, max_len=10, beam_size=3, device="cpu"
    )
    beam1_out = beam_search_decode(
        model, src_batch, src_pad_id=0, sos_id=1, eos_id=2, max_len=10, beam_size=1, device="cpu"
    )

    assert len(greedy_out) == 2
    assert len(beam_out) == 2
    assert greedy_out[0][0] == sample_tokenizer.sos_id
    assert beam_out[0][0] == sample_tokenizer.sos_id
    assert len(greedy_out[0]) <= 10
    assert len(beam_out[0]) <= 10
    assert beam1_out == greedy_out
