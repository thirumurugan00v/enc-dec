"""Inference service executing actual PyTorch Transformer transliteration.

ZERO hardcoded dictionaries, ZERO rule-based mappings, ZERO fake fallbacks.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from app.models import (
    numpy_beam_search_decode,
    numpy_decode_with_attention,
    numpy_greedy_decode,
)
from app.schemas.transliteration import AttentionResponse, DecodingMethod, TransliterateResponse
from app.services.language_registry import get_language_spec, resolve_language_code
from app.services.model_registry import LoadedModelBundle, ModelRegistry
from app.utils.text import nfc_normalize, split_transliteration_segments

try:
    import torch
    from app.models import beam_search_decode, create_causal_mask, decode_with_attention, greedy_decode

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)


class TransliterationError(Exception):
    """Base error for transliteration service failures."""


class UnsupportedLanguageError(TransliterationError):
    """Raised when the requested target language is unknown or not yet supported."""


class ModelUnavailableError(TransliterationError):
    """Raised when no trained PyTorch model is loaded for the requested language."""


class InputValidationError(TransliterationError):
    """Raised when input text violates runtime constraints."""


class TransliterationService:
    """Performs neural transliteration using loaded custom Transformer models."""

    def __init__(
        self,
        registry: ModelRegistry,
        max_input_length: int = 512,
        max_batch_size: int = 32,
        default_beam_size: int = 4,
    ) -> None:
        self.registry = registry
        self.max_input_length = max_input_length
        self.max_batch_size = max_batch_size
        self.default_beam_size = default_beam_size

    def _validate_and_get_bundle(self, target_language: str) -> tuple[str, LoadedModelBundle]:
        lang_code = resolve_language_code(target_language)
        if lang_code is None:
            raise UnsupportedLanguageError(
                f"Target language '{target_language}' is not recognized. "
                "Supported planned languages include Tamil (ta), Hindi (hi), Telugu (te), "
                "Malayalam (ml), Kannada (kn), Bengali (bn), Gujarati (gu), Marathi (mr), and Punjabi (pa)."
            )

        spec = get_language_spec(lang_code)
        bundle = self.registry.get_bundle(lang_code)
        if bundle is None:
            if lang_code == "ta":
                detail = self.registry.get_load_error(lang_code) or (
                    "The Tamil Transformer model has not been trained or integrated yet."
                )
                raise ModelUnavailableError(detail)
            lang_name = spec.name if spec else lang_code
            raise UnsupportedLanguageError(
                f"{lang_name} ({lang_code}) is coming soon and does not yet have a trained model integrated."
            )
        return lang_code, bundle

    def transliterate(
        self,
        text: str,
        target_language: str = "ta",
        decoding_method: DecodingMethod = "beam",
        beam_size: int | None = None,
    ) -> TransliterateResponse:
        if not text or not text.strip():
            raise InputValidationError("Input text cannot be empty.")
        if len(text) > self.max_input_length:
            raise InputValidationError(
                f"Input length ({len(text)}) exceeds maximum allowed length ({self.max_input_length})."
            )

        lang_code, bundle = self._validate_and_get_bundle(target_language)
        effective_beam = beam_size if beam_size is not None else self.default_beam_size
        if decoding_method == "greedy":
            effective_beam = None

        start_ns = time.perf_counter_ns()
        output_text = self._run_model_on_text(
            bundle=bundle,
            text=text,
            lang_code=lang_code,
            decoding_method=decoding_method,
            beam_size=effective_beam or self.default_beam_size,
        )
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        return TransliterateResponse(
            original_text=text,
            transliterated_text=output_text,
            target_language=lang_code,
            decoding_method=decoding_method,
            beam_size=effective_beam,
            inference_time_ms=round(elapsed_ms, 3),
        )

    def transliterate_batch(
        self,
        texts: list[str],
        target_language: str = "ta",
        decoding_method: DecodingMethod = "beam",
        beam_size: int | None = None,
    ) -> tuple[list[TransliterateResponse], str, float]:
        if not texts:
            raise InputValidationError("Batch input list cannot be empty.")
        if len(texts) > self.max_batch_size:
            raise InputValidationError(
                f"Batch size ({len(texts)}) exceeds maximum allowed ({self.max_batch_size})."
            )
        for idx, item in enumerate(texts):
            if not item or not item.strip():
                raise InputValidationError(f"Batch item {idx} cannot be empty.")
            if len(item) > self.max_input_length:
                raise InputValidationError(
                    f"Batch item {idx} length ({len(item)}) exceeds max ({self.max_input_length})."
                )

        lang_code, bundle = self._validate_and_get_bundle(target_language)
        effective_beam = beam_size if beam_size is not None else self.default_beam_size

        total_start_ns = time.perf_counter_ns()
        results: list[TransliterateResponse] = []
        for item in texts:
            item_start_ns = time.perf_counter_ns()
            output_text = self._run_model_on_text(
                bundle=bundle,
                text=item,
                lang_code=lang_code,
                decoding_method=decoding_method,
                beam_size=effective_beam,
            )
            item_elapsed_ms = (time.perf_counter_ns() - item_start_ns) / 1_000_000.0
            results.append(
                TransliterateResponse(
                    original_text=item,
                    transliterated_text=output_text,
                    target_language=lang_code,
                    decoding_method=decoding_method,
                    beam_size=effective_beam if decoding_method == "beam" else None,
                    inference_time_ms=round(item_elapsed_ms, 3),
                )
            )
        total_elapsed_ms = (time.perf_counter_ns() - total_start_ns) / 1_000_000.0
        return results, lang_code, round(total_elapsed_ms, 3)

    def _run_model_on_text(
        self,
        bundle: LoadedModelBundle,
        text: str,
        lang_code: str,
        decoding_method: DecodingMethod,
        beam_size: int,
    ) -> str:
        """Split text into Latin word segments, infer with Transformer, and rejoin."""
        segments = split_transliteration_segments(text)
        word_indices = [i for i, (_, should_tl) in enumerate(segments) if should_tl]
        if not word_indices:
            return nfc_normalize(text)

        tokenizer = bundle.tokenizer
        config = bundle.config
        max_len = config.max_seq_len
        use_lang = lang_code if tokenizer.is_multilingual() else None
        start_sos_id = tokenizer.tgt_lang_token_id(lang_code) if use_lang else tokenizer.sos_id

        encoded_words = [
            tokenizer.encode_source(
                segments[i][0],
                max_len=max_len,
                add_sos=True,
                add_eos=True,
                lang_code=use_lang,
            )
            for i in word_indices
        ]
        max_src_len = max(len(seq) for seq in encoded_words)
        if bundle.backend == "numpy" or not TORCH_AVAILABLE:
            src_arr = np.full((len(encoded_words), max_src_len), fill_value=tokenizer.pad_id, dtype=np.int64)
            for row_idx, seq in enumerate(encoded_words):
                src_arr[row_idx, : len(seq)] = seq
            if decoding_method == "greedy":
                pred_ids_batch = numpy_greedy_decode(
                    model=bundle.model,
                    src_batch=src_arr,
                    src_pad_id=tokenizer.pad_id,
                    sos_id=start_sos_id,
                    eos_id=tokenizer.eos_id,
                    max_len=max_len,
                )
            else:
                pred_ids_batch = numpy_beam_search_decode(
                    model=bundle.model,
                    src_batch=src_arr,
                    src_pad_id=tokenizer.pad_id,
                    sos_id=start_sos_id,
                    eos_id=tokenizer.eos_id,
                    max_len=max_len,
                    beam_size=beam_size,
                )
        else:
            src_tensor = torch.full(
                (len(encoded_words), max_src_len),
                fill_value=tokenizer.pad_id,
                dtype=torch.long,
                device=bundle.device,
            )
            for row_idx, seq in enumerate(encoded_words):
                src_tensor[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)

            if decoding_method == "greedy":
                pred_ids_batch = greedy_decode(
                    model=bundle.model,
                    src=src_tensor,
                    src_pad_id=tokenizer.pad_id,
                    sos_id=start_sos_id,
                    eos_id=tokenizer.eos_id,
                    max_len=max_len,
                    device=bundle.device,
                )
            else:
                pred_ids_batch = beam_search_decode(
                    model=bundle.model,
                    src=src_tensor,
                    src_pad_id=tokenizer.pad_id,
                    sos_id=start_sos_id,
                    eos_id=tokenizer.eos_id,
                    max_len=max_len,
                    beam_size=beam_size,
                    device=bundle.device,
                )

        reconstructed: list[str] = [seg_text for seg_text, _ in segments]
        for seg_idx, pred_ids in zip(word_indices, pred_ids_batch):
            reconstructed[seg_idx] = tokenizer.decode_target(pred_ids, strip_special=True)

        return nfc_normalize("".join(reconstructed))

    def extract_attention(
        self,
        text: str,
        target_language: str = "ta",
    ) -> AttentionResponse:
        """Extract real encoder, decoder, and cross-attention weights from greedy decoding."""
        cleaned = text.strip()
        if not cleaned:
            raise InputValidationError("Input text cannot be empty.")
        if len(cleaned) > 120:
            raise InputValidationError(
                "Attention inspection supports up to 120 characters for readable heatmaps."
            )

        lang_code, bundle = self._validate_and_get_bundle(target_language)
        tokenizer = bundle.tokenizer
        config = bundle.config

        use_lang = lang_code if tokenizer.is_multilingual() else None
        start_sos_id = tokenizer.tgt_lang_token_id(lang_code) if use_lang else tokenizer.sos_id

        start_ns = time.perf_counter_ns()
        src_ids = tokenizer.encode_source(
            cleaned, max_len=config.max_seq_len, add_sos=True, add_eos=True, lang_code=use_lang
        )
        if bundle.backend == "numpy" or not TORCH_AVAILABLE:
            generated_ids, attns = numpy_decode_with_attention(
                model=bundle.model,
                src_single=np.asarray([src_ids], dtype=np.int64),
                src_pad_id=tokenizer.pad_id,
                sos_id=start_sos_id,
                eos_id=tokenizer.eos_id,
                max_len=config.max_seq_len,
            )
            tgt_in_ids = generated_ids[:-1] if len(generated_ids) > 1 else generated_ids
            causal = np.tril(np.ones((len(tgt_in_ids), len(tgt_in_ids)), dtype=np.int64)).tolist()
            pe_dims = min(config.d_model, 16)
            pe_slice = bundle.model.pos_encoding.pe[0, : len(src_ids), :pe_dims].tolist()
        else:
            src_tensor = torch.tensor([src_ids], dtype=torch.long, device=bundle.device)
            generated_ids, attns = decode_with_attention(
                model=bundle.model,
                src=src_tensor,
                src_pad_id=tokenizer.pad_id,
                sos_id=start_sos_id,
                eos_id=tokenizer.eos_id,
                max_len=config.max_seq_len,
                device=bundle.device,
            )
            tgt_in_ids = generated_ids[:-1] if len(generated_ids) > 1 else generated_ids
            causal = create_causal_mask(len(tgt_in_ids))[0, 0].to(torch.int64).tolist()
            pe_dims = min(config.d_model, 16)
            pe_slice = bundle.model.pos_encoding.pe[0, : len(src_ids), :pe_dims].cpu().tolist()
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        transliterated = tokenizer.decode_target(generated_ids, strip_special=True)
        src_tokens = [tokenizer.src_id_to_char.get(int(i), "<unk>") for i in src_ids]
        tgt_tokens = [tokenizer.tgt_id_to_char.get(int(i), "<unk>") for i in tgt_in_ids]

        def round_4d(tensors: list[Any]) -> list[list[list[list[float]]]]:
            return [
                [
                    [[round(float(v), 5) for v in row] for row in head.tolist()]
                    for head in layer
                ]
                for layer in tensors
            ]

        return AttentionResponse(
            original_text=cleaned,
            transliterated_text=transliterated,
            target_language=lang_code,
            source_tokens=src_tokens,
            target_tokens=tgt_tokens,
            num_encoder_layers=config.num_encoder_layers,
            num_decoder_layers=config.num_decoder_layers,
            num_heads=config.n_heads,
            d_model=config.d_model,
            encoder_self_attention=round_4d(attns["encoder_self_attention"]),
            decoder_self_attention=round_4d(attns["decoder_self_attention"]),
            cross_attention=round_4d(attns["cross_attention"]),
            causal_mask=causal,
            positional_encoding=[[round(float(v), 5) for v in row] for row in pe_slice],
            inference_time_ms=round(elapsed_ms, 3),
        )
