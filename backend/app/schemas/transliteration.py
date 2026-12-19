"""Pydantic models for TranslitAI API endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

DecodingMethod = Literal["greedy", "beam"]


class TransliterateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Romanized input text.")
    target_language: str = Field(
        default="ta",
        min_length=2,
        max_length=20,
        description="Target language code (e.g., 'ta' for Tamil) or name.",
    )
    decoding_method: DecodingMethod = Field(
        default="beam",
        description="Decoding strategy: 'greedy' or 'beam'.",
    )
    beam_size: int | None = Field(
        default=None,
        ge=1,
        le=8,
        description="Optional beam width when decoding_method='beam'.",
    )

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Input text cannot be empty or whitespace only.")
        return value


class TransliterateResponse(BaseModel):
    original_text: str
    transliterated_text: str
    target_language: str
    decoding_method: DecodingMethod
    beam_size: int | None = None
    inference_time_ms: float


class BatchTransliterateRequest(BaseModel):
    texts: list[str] = Field(
        ..., min_length=1, max_length=64, description="List of Romanized inputs."
    )
    target_language: str = Field(default="ta", min_length=2, max_length=20)
    decoding_method: DecodingMethod = Field(default="beam")
    beam_size: int | None = Field(default=None, ge=1, le=8)

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, items: list[str]) -> list[str]:
        for idx, item in enumerate(items):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Item at index {idx} cannot be empty or whitespace only.")
        return items


class BatchTransliterateResponse(BaseModel):
    results: list[TransliterateResponse]
    target_language: str
    decoding_method: DecodingMethod
    total_inference_time_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_name: str
    model_loaded: bool
    operational_languages: list[str]
    device: str | None = None
    message: str


class LanguageInfo(BaseModel):
    code: str
    name: str
    native_name: str
    script: str
    operational: bool
    status: Literal["operational", "awaiting_model", "coming_soon"]
    description: str


class LanguagesResponse(BaseModel):
    languages: list[LanguageInfo]
    operational_count: int


class ModelInfoResponse(BaseModel):
    available: bool
    language: str
    architecture: str
    message: str
    total_parameters: int | None = None
    trainable_parameters: int | None = None
    d_model: int | None = None
    n_heads: int | None = None
    num_encoder_layers: int | None = None
    num_decoder_layers: int | None = None
    d_ff: int | None = None
    dropout: float | None = None
    max_seq_len: int | None = None
    src_vocab_size: int | None = None
    tgt_vocab_size: int | None = None
    device: str | None = None
    training_info: dict[str, Any] | None = None
    missing_artifacts: list[str] = Field(default_factory=list)


class EvaluationResponse(BaseModel):
    available: bool
    language: str
    message: str
    metrics: dict[str, Any] | None = None
    training_history: dict[str, Any] | None = None


class AttentionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=120, description="Single Romanized word/short text to inspect.")
    target_language: str = Field(default="ta", min_length=2, max_length=20)
    layer_index: int | None = Field(default=None, ge=0, description="Optional layer index filter.")
    head_index: int | None = Field(default=None, ge=0, description="Optional head index filter.")

    @field_validator("text")
    @classmethod
    def reject_blank_attention_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Input text cannot be empty or whitespace only.")
        return value.strip()


class AttentionResponse(BaseModel):
    original_text: str
    transliterated_text: str
    target_language: str
    source_tokens: list[str]
    target_tokens: list[str]
    num_encoder_layers: int
    num_decoder_layers: int
    num_heads: int
    d_model: int
    encoder_self_attention: list[list[list[list[float]]]]  # [layer][head][src][src]
    decoder_self_attention: list[list[list[list[float]]]]  # [layer][head][tgt_in][tgt_in]
    cross_attention: list[list[list[list[float]]]]         # [layer][head][tgt_in][src]
    causal_mask: list[list[int]]                           # [tgt_in][tgt_in] (1=attend, 0=masked)
    positional_encoding: list[list[float]]                 # [src_len][min(d_model, 16)]
    inference_time_ms: float
