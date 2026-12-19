"""Custom PyTorch Encoder–Decoder Transformer for character-level transliteration.

Implements all core components explicitly without relying on pretrained models:
- Sinusoidal Positional Encoding
- Multi-Head Scaled Dot-Product Attention (self-attention & cross-attention)
- Position-wise Feed-Forward Network
- Residual connections and Pre-Layer Normalization
- Padding masks and Causal masks
- Safe checkpoint saving & loading utilities
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


def create_src_padding_mask(src: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Create source padding mask of shape [batch, 1, 1, src_len].

    Boolean convention: True = valid token (attend), False = PAD (mask out).
    """
    return (src != pad_id).unsqueeze(1).unsqueeze(2)


def create_causal_mask(seq_len: int, device: torch.device | None = None) -> torch.Tensor:
    """Create causal lower-triangular mask of shape [1, 1, seq_len, seq_len].

    Boolean convention: True = allowed to attend, False = future position (mask out).
    """
    return torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)


def create_tgt_mask(tgt: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Combine target padding mask and causal mask -> [batch, 1, tgt_len, tgt_len].

    Boolean convention: True = allowed to attend, False = masked out.
    """
    tgt_len = tgt.size(1)
    pad_mask = (tgt != pad_id).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
    causal_mask = create_causal_mask(tgt_len, device=tgt.device)  # [1, 1, T, T]
    return pad_mask & causal_mask


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_seq_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Shape: [1, max_seq_len, d_model]
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Input sequence length {seq_len} exceeds PositionalEncoding max_seq_len {self.pe.size(1)}."
            )
        x = x + self.pe[:, :seq_len, :].to(dtype=x.dtype, device=x.device)
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """Explicit Multi-Head Scaled Dot-Product Attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-head attention.

        Args:
            query: [batch, q_len, d_model]
            key:   [batch, k_len, d_model]
            value: [batch, k_len, d_model]
            mask:  Optional bool tensor broadcastable to [batch, n_heads, q_len, k_len].
                   True = attend, False = mask out.

        Returns:
            output: [batch, q_len, d_model]
            attn_weights: [batch, n_heads, q_len, k_len]
        """
        batch_size = query.size(0)
        q_len = query.size(1)
        k_len = key.size(1)

        q = self.w_q(query).view(batch_size, q_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(key).view(batch_size, k_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(value).view(batch_size, k_len, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            # Use finfo.min instead of -inf for AMP/fp16 stability
            fill_value = torch.finfo(scores.dtype).min
            scores = scores.masked_fill(~mask, fill_value)

        attn_weights = F.softmax(scores, dim=-1)
        # Ensure padded query positions do not produce NaN if a row was fully masked
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        attn_weights_dropped = self.attn_dropout(attn_weights)

        context = torch.matmul(attn_weights_dropped, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)
        output = self.w_o(context)
        return output, attn_weights


class PositionwiseFeedForward(nn.Module):
    """Two-layer feed-forward network with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))


class EncoderLayer(nn.Module):
    """Single Pre-LN Transformer Encoder block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(p=dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Self-attention with residual connection
        normed = self.norm1(x)
        attn_out, attn_weights = self.self_attn(normed, normed, normed, mask=src_mask)
        x = x + self.dropout1(attn_out)

        # Feed-forward network with residual connection
        normed = self.norm2(x)
        x = x + self.dropout2(self.ffn(normed))
        if return_attention:
            return x, attn_weights
        return x


class DecoderLayer(nn.Module):
    """Single Pre-LN Transformer Decoder block with self- and cross-attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(p=dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Masked self-attention with residual connection
        normed = self.norm1(x)
        self_out, self_attn_weights = self.self_attn(normed, normed, normed, mask=tgt_mask)
        x = x + self.dropout1(self_out)

        # Encoder-decoder cross-attention with residual connection
        normed = self.norm2(x)
        cross_out, cross_attn_weights = self.cross_attn(normed, memory, memory, mask=src_mask)
        x = x + self.dropout2(cross_out)

        # Feed-forward network with residual connection
        normed = self.norm3(x)
        x = x + self.dropout3(self.ffn(normed))
        if return_attention:
            return x, self_attn_weights, cross_attn_weights
        return x


class EncoderDecoderTransformer(nn.Module):
    """Custom character-level Encoder–Decoder Transformer for transliteration."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.d_model = config.d_model
        self.embed_scale = math.sqrt(config.d_model)

        self.src_embedding = nn.Embedding(
            config.src_vocab_size, config.d_model, padding_idx=config.pad_id
        )
        self.tgt_embedding = nn.Embedding(
            config.tgt_vocab_size, config.d_model, padding_idx=config.pad_id
        )
        self.pos_encoding = PositionalEncoding(
            d_model=config.d_model,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
        )

        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(config.d_model, config.n_heads, config.d_ff, config.dropout)
                for _ in range(config.num_encoder_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(config.d_model)

        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(config.d_model, config.n_heads, config.d_ff, config.dropout)
                for _ in range(config.num_decoder_layers)
            ]
        )
        self.decoder_norm = nn.LayerNorm(config.d_model)

        self.output_projection = nn.Linear(config.d_model, config.tgt_vocab_size)
        self._init_parameters()

    def _init_parameters(self) -> None:
        for name, param in self.named_parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        # Keep padding token embeddings at zero
        with torch.no_grad():
            self.src_embedding.weight[self.config.pad_id].zero_()
            self.tgt_embedding.weight[self.config.pad_id].zero_()

    def encode(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Encode source token IDs [batch, src_len] into memory [batch, src_len, d_model]."""
        if src_mask is None:
            src_mask = create_src_padding_mask(src, self.config.pad_id)
        x = self.src_embedding(src) * self.embed_scale
        x = self.pos_encoding(x)
        enc_attentions: list[torch.Tensor] = []
        for layer in self.encoder_layers:
            if return_attention:
                x, attn = layer(x, src_mask=src_mask, return_attention=True)
                enc_attentions.append(attn)
            else:
                x = layer(x, src_mask=src_mask)
        memory = self.encoder_norm(x)
        if return_attention:
            return memory, enc_attentions
        return memory

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Decode target token IDs [batch, tgt_len] into logits [batch, tgt_len, tgt_vocab_size]."""
        if tgt_mask is None:
            tgt_mask = create_tgt_mask(tgt, self.config.pad_id)
        x = self.tgt_embedding(tgt) * self.embed_scale
        x = self.pos_encoding(x)
        dec_self_attentions: list[torch.Tensor] = []
        cross_attentions: list[torch.Tensor] = []
        for layer in self.decoder_layers:
            if return_attention:
                x, self_attn, cross_attn = layer(
                    x, memory=memory, tgt_mask=tgt_mask, src_mask=src_mask, return_attention=True
                )
                dec_self_attentions.append(self_attn)
                cross_attentions.append(cross_attn)
            else:
                x = layer(x, memory=memory, tgt_mask=tgt_mask, src_mask=src_mask)
        x = self.decoder_norm(x)
        logits = self.output_projection(x)
        if return_attention:
            return logits, dec_self_attentions, cross_attentions
        return logits

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
        """Teacher-forced forward pass returning logits [batch, tgt_len, tgt_vocab_size].

        When return_attention=True, also returns a dict with keys:
        - "encoder_self_attention": list of [batch, n_heads, src_len, src_len] per encoder layer
        - "decoder_self_attention": list of [batch, n_heads, tgt_len, tgt_len] per decoder layer
        - "cross_attention":        list of [batch, n_heads, tgt_len, src_len] per decoder layer
        """
        if src_mask is None:
            src_mask = create_src_padding_mask(src, self.config.pad_id)
        if tgt_mask is None:
            tgt_mask = create_tgt_mask(tgt, self.config.pad_id)
        if return_attention:
            memory, enc_attns = self.encode(src, src_mask=src_mask, return_attention=True)
            logits, dec_self_attns, cross_attns = self.decode(
                tgt, memory=memory, tgt_mask=tgt_mask, src_mask=src_mask, return_attention=True
            )
            return logits, {
                "encoder_self_attention": enc_attns,
                "decoder_self_attention": dec_self_attns,
                "cross_attention": cross_attns,
            }
        memory = self.encode(src, src_mask=src_mask)
        logits = self.decode(tgt, memory=memory, tgt_mask=tgt_mask, src_mask=src_mask)
        return logits

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return total number of model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


def save_model_checkpoint(
    model: EncoderDecoderTransformer,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save weights-only PyTorch checkpoint compatible with weights_only=True loading.

    Optional metadata is intentionally saved separately in model_config.json /
    evaluation.json for safety and clean inspection.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Save pure tensor state dict so torch.load(..., weights_only=True) succeeds cleanly
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state_dict, target)
    _ = metadata  # Reserved for caller-managed sidecar JSON files


def load_model_checkpoint(
    model_path: str | Path,
    config: ModelConfig,
    device: torch.device | str = "cpu",
) -> EncoderDecoderTransformer:
    """Load a trusted self-produced weights-only checkpoint into a fresh Transformer."""
    torch_device = torch.device(device)
    model = EncoderDecoderTransformer(config)
    raw = torch.load(Path(model_path), map_location=torch_device, weights_only=True)

    # Support either direct state_dict or wrapped {"model_state_dict": ...} dict
    if isinstance(raw, dict) and "model_state_dict" in raw and isinstance(raw["model_state_dict"], dict):
        state_dict = raw["model_state_dict"]
    elif isinstance(raw, dict):
        state_dict = raw
    else:
        raise ValueError(f"Unsupported checkpoint structure in {model_path}.")

    model.load_state_dict(state_dict, strict=True)
    model.to(torch_device)
    model.eval()
    return model
