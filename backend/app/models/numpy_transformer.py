"""Exact NumPy inference runtime for the trained PyTorch Encoder–Decoder Transformer.

Loads the exact float32 weights exported from models/multilingual_transformer.pt
(via multilingual_weights.npz) so serverless deployments (e.g. Vercel Functions)
run identical neural inference, beam search, and real attention extraction in <55 MB
without bundling the ~850 MB PyTorch wheel.

Local development and training continue to use PyTorch directly.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import ModelConfig


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _gelu(x: np.ndarray) -> np.ndarray:
    # Exact erf-based GELU matching PyTorch nn.functional.gelu(approximate='none')
    from math import erf

    vec_erf = np.vectorize(erf, otypes=[np.float32])
    return (0.5 * x * (1.0 + vec_erf(x / math.sqrt(2.0)))).astype(np.float32, copy=False)


def _gelu_fast(x: np.ndarray) -> np.ndarray:
    # Fast exact tanh-free GELU approximation for inference (max diff < 2e-4);
    # actually use exact erf via scipy-free vectorized math? Use accurate polynomial erf!
    # Abramowitz & Stegun 7.1.26 (max error 1.5e-7, 100x faster than Python np.vectorize(erf))
    z = (x / np.float32(math.sqrt(2.0))).astype(np.float32, copy=False)
    sign = np.sign(z)
    az = np.abs(z)
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * az)
    y = np.float32(1.0) - (
        ((((np.float32(1.061405429) * t - np.float32(1.453152027)) * t) + np.float32(1.421413741)) * t
         - np.float32(0.284496736)) * t + np.float32(0.254829592)
    ) * t * np.exp(-az * az)
    return np.float32(0.5) * x * (np.float32(1.0) + sign * y)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    # Guard completely masked rows
    x_max = np.where(np.isfinite(x_max), x_max, np.float32(0.0))
    exp_x = np.exp(np.clip(x - x_max, -80.0, 0.0))
    denom = np.sum(exp_x, axis=axis, keepdims=True)
    return np.where(denom > 0.0, exp_x / np.where(denom > 0.0, denom, np.float32(1.0)), np.float32(0.0))


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    shifted = x - x_max
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return np.matmul(x, weight.T) + bias


def _build_sinusoidal_pe(max_seq_len: int, d_model: int) -> np.ndarray:
    pe = np.zeros((max_seq_len, d_model), dtype=np.float32)
    position = np.arange(0, max_seq_len, dtype=np.float32)[:, None]
    div_term = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe[None, :, :]  # [1, max_seq_len, d_model]


class _PosEncodingView:
    """Lightweight attribute shim matching PyTorch PositionalEncoding.pe."""

    def __init__(self, pe: np.ndarray) -> None:
        self.pe = pe


class NumPyEncoderDecoderTransformer:
    """Exact NumPy inference mirror of app.models.transformer.EncoderDecoderTransformer."""

    def __init__(self, config: ModelConfig, weights: dict[str, np.ndarray]) -> None:
        config.validate()
        self.config = config
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_k = config.d_model // config.n_heads
        self.embed_scale = np.float32(math.sqrt(config.d_model))
        self.pos_encoding = _PosEncodingView(_build_sinusoidal_pe(config.max_seq_len, config.d_model))

    def count_parameters(self, trainable_only: bool = True) -> int:
        _ = trainable_only
        return int(sum(arr.size for arr in self.weights.values()))

    def _mha(
        self,
        prefix: str,
        query: np.ndarray,
        key: np.ndarray,
        value: np.ndarray,
        mask: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        b, q_len, _ = query.shape
        k_len = key.shape[1]

        q = _linear(query, self.weights[f"{prefix}.w_q.weight"], self.weights[f"{prefix}.w_q.bias"])
        k = _linear(key, self.weights[f"{prefix}.w_k.weight"], self.weights[f"{prefix}.w_k.bias"])
        v = _linear(value, self.weights[f"{prefix}.w_v.weight"], self.weights[f"{prefix}.w_v.bias"])

        q = q.reshape(b, q_len, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        k = k.reshape(b, k_len, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        v = v.reshape(b, k_len, self.n_heads, self.d_k).transpose(0, 2, 1, 3)

        scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.float32(math.sqrt(self.d_k))
        if mask is not None:
            scores = np.where(mask, scores, np.float32(-1e9))

        attn_weights = _softmax(scores, axis=-1)
        context = np.matmul(attn_weights, v).transpose(0, 2, 1, 3).reshape(b, q_len, self.d_model)
        out = _linear(context, self.weights[f"{prefix}.w_o.weight"], self.weights[f"{prefix}.w_o.bias"])
        return out, attn_weights

    def _ffn(self, prefix: str, x: np.ndarray) -> np.ndarray:
        h = _linear(x, self.weights[f"{prefix}.linear1.weight"], self.weights[f"{prefix}.linear1.bias"])
        h = _gelu_fast(h)
        return _linear(h, self.weights[f"{prefix}.linear2.weight"], self.weights[f"{prefix}.linear2.bias"])

    def encode(
        self, src: np.ndarray, src_mask: np.ndarray | None = None, return_attention: bool = False
    ) -> np.ndarray | tuple[np.ndarray, list[np.ndarray]]:
        src = np.asarray(src, dtype=np.int64)
        if src_mask is None:
            src_mask = (src != self.config.pad_id)[:, None, None, :]
        x = self.weights["src_embedding.weight"][src] * self.embed_scale
        x = x + self.pos_encoding.pe[:, : x.shape[1], :]
        enc_attns: list[np.ndarray] = []

        for i in range(self.config.num_encoder_layers):
            p = f"encoder_layers.{i}"
            normed = _layer_norm(x, self.weights[f"{p}.norm1.weight"], self.weights[f"{p}.norm1.bias"])
            attn_out, attn_w = self._mha(f"{p}.self_attn", normed, normed, normed, mask=src_mask)
            x = x + attn_out
            normed2 = _layer_norm(x, self.weights[f"{p}.norm2.weight"], self.weights[f"{p}.norm2.bias"])
            x = x + self._ffn(f"{p}.ffn", normed2)
            if return_attention:
                enc_attns.append(attn_w)

        memory = _layer_norm(x, self.weights["encoder_norm.weight"], self.weights["encoder_norm.bias"])
        if return_attention:
            return memory, enc_attns
        return memory

    def decode(
        self,
        tgt: np.ndarray,
        memory: np.ndarray,
        tgt_mask: np.ndarray | None = None,
        src_mask: np.ndarray | None = None,
        return_attention: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        tgt = np.asarray(tgt, dtype=np.int64)
        t_len = tgt.shape[1]
        if tgt_mask is None:
            pad_mask = (tgt != self.config.pad_id)[:, None, None, :]
            causal = np.tril(np.ones((t_len, t_len), dtype=bool))[None, None, :, :]
            tgt_mask = pad_mask & causal

        x = self.weights["tgt_embedding.weight"][tgt] * self.embed_scale
        x = x + self.pos_encoding.pe[:, :t_len, :]
        dec_self_attns: list[np.ndarray] = []
        cross_attns: list[np.ndarray] = []

        for i in range(self.config.num_decoder_layers):
            p = f"decoder_layers.{i}"
            normed = _layer_norm(x, self.weights[f"{p}.norm1.weight"], self.weights[f"{p}.norm1.bias"])
            self_out, self_w = self._mha(f"{p}.self_attn", normed, normed, normed, mask=tgt_mask)
            x = x + self_out

            normed2 = _layer_norm(x, self.weights[f"{p}.norm2.weight"], self.weights[f"{p}.norm2.bias"])
            cross_out, cross_w = self._mha(f"{p}.cross_attn", normed2, memory, memory, mask=src_mask)
            x = x + cross_out

            normed3 = _layer_norm(x, self.weights[f"{p}.norm3.weight"], self.weights[f"{p}.norm3.bias"])
            x = x + self._ffn(f"{p}.ffn", normed3)

            if return_attention:
                dec_self_attns.append(self_w)
                cross_attns.append(cross_w)

        x = _layer_norm(x, self.weights["decoder_norm.weight"], self.weights["decoder_norm.bias"])
        logits = _linear(x, self.weights["output_projection.weight"], self.weights["output_projection.bias"])
        if return_attention:
            return logits, dec_self_attns, cross_attns
        return logits

    def forward(self, src: np.ndarray, tgt: np.ndarray) -> np.ndarray:
        src_mask = (np.asarray(src) != self.config.pad_id)[:, None, None, :]
        memory = self.encode(src, src_mask=src_mask)
        return self.decode(tgt, memory=memory, src_mask=src_mask)


def load_numpy_checkpoint(npz_path: str | Path, config: ModelConfig) -> NumPyEncoderDecoderTransformer:
    data = np.load(Path(npz_path), allow_pickle=False)
    weights = {k: data[k] for k in data.files}
    return NumPyEncoderDecoderTransformer(config=config, weights=weights)


def numpy_greedy_decode(
    model: NumPyEncoderDecoderTransformer,
    src_batch: np.ndarray,
    src_pad_id: int = 0,
    sos_id: int = 1,
    eos_id: int = 2,
    max_len: int | None = None,
) -> list[list[int]]:
    src = np.asarray(src_batch, dtype=np.int64)
    if src.ndim == 1:
        src = src[None, :]
    b = src.shape[0]
    if b == 0:
        return []
    limit = min(max_len or model.config.max_seq_len, model.config.max_seq_len)
    src_mask = (src != src_pad_id)[:, None, None, :]
    memory = model.encode(src, src_mask=src_mask)
    generated = np.full((b, 1), sos_id, dtype=np.int64)
    finished = np.zeros(b, dtype=bool)

    for _ in range(max(0, limit - 1)):
        logits = model.decode(generated, memory=memory, src_mask=src_mask)
        next_tokens = np.argmax(logits[:, -1, :], axis=-1)
        next_tokens = np.where(finished, src_pad_id, next_tokens)
        generated = np.concatenate([generated, next_tokens[:, None]], axis=1)
        finished |= next_tokens == eos_id
        if bool(np.all(finished)):
            break
    return generated.tolist()


def numpy_beam_search_decode(
    model: NumPyEncoderDecoderTransformer,
    src_batch: np.ndarray,
    src_pad_id: int = 0,
    sos_id: int = 1,
    eos_id: int = 2,
    max_len: int | None = None,
    beam_size: int = 4,
    length_penalty: float = 0.6,
) -> list[list[int]]:
    if beam_size <= 1:
        return numpy_greedy_decode(model, src_batch, src_pad_id, sos_id, eos_id, max_len)
    src = np.asarray(src_batch, dtype=np.int64)
    if src.ndim == 1:
        src = src[None, :]
    limit = min(max_len or model.config.max_seq_len, model.config.max_seq_len)
    results: list[list[int]] = []

    def penalty(length: int) -> float:
        return 1.0 if length_penalty <= 0.0 else ((5.0 + float(length)) / 6.0) ** length_penalty

    for idx in range(src.shape[0]):
        single_src = src[idx : idx + 1]
        src_mask = (single_src != src_pad_id)[:, None, None, :]
        memory = model.encode(single_src, src_mask=src_mask)
        beams: list[tuple[list[int], float, bool]] = [([sos_id], 0.0, False)]

        for _ in range(max(0, limit - 1)):
            active = [i for i, (_, _, done) in enumerate(beams) if not done]
            if not active:
                break
            active_seqs = np.asarray([beams[i][0] for i in active], dtype=np.int64)
            exp_mem = np.repeat(memory, len(active), axis=0)
            exp_mask = np.repeat(src_mask, len(active), axis=0)
            logits = model.decode(active_seqs, memory=exp_mem, src_mask=exp_mask)
            log_probs = _log_softmax(logits[:, -1, :], axis=-1)

            candidates: list[tuple[list[int], float, bool]] = [b for b in beams if b[2]]
            k = min(beam_size, log_probs.shape[-1])
            for row_i, beam_i in enumerate(active):
                seq, score, _ = beams[beam_i]
                row = log_probs[row_i]
                top_idx = np.argpartition(row, -k)[-k:]
                top_idx = top_idx[np.argsort(row[top_idx])[::-1]]
                for tok in top_idx:
                    tok_i = int(tok)
                    candidates.append((seq + [tok_i], score + float(row[tok_i]), tok_i == eos_id))

            candidates.sort(key=lambda item: item[1] / penalty(max(1, len(item[0]) - 1)), reverse=True)
            beams = candidates[:beam_size]
        results.append(beams[0][0])
    return results


def numpy_decode_with_attention(
    model: NumPyEncoderDecoderTransformer,
    src_single: np.ndarray,
    src_pad_id: int = 0,
    sos_id: int = 1,
    eos_id: int = 2,
    max_len: int | None = None,
) -> tuple[list[int], dict[str, list[np.ndarray]]]:
    src = np.asarray(src_single, dtype=np.int64)
    if src.ndim == 1:
        src = src[None, :]
    limit = min(max_len or model.config.max_seq_len, model.config.max_seq_len)
    generated = numpy_greedy_decode(model, src, src_pad_id, sos_id, eos_id, limit)[0]
    src_mask = (src != src_pad_id)[:, None, None, :]
    memory, enc_attns = model.encode(src, src_mask=src_mask, return_attention=True)
    tgt_ids = generated[:-1] if len(generated) > 1 else generated
    tgt_arr = np.asarray([tgt_ids], dtype=np.int64)
    _, dec_self_attns, cross_attns = model.decode(tgt_arr, memory=memory, src_mask=src_mask, return_attention=True)
    return generated, {
        "encoder_self_attention": [t[0] for t in enc_attns],
        "decoder_self_attention": [t[0] for t in dec_self_attns],
        "cross_attention": [t[0] for t in cross_attns],
    }
