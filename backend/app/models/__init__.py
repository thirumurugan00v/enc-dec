"""Shared deep learning models, tokenization, and decoding modules.

PyTorch is imported lazily when available so lightweight serverless runtimes
(such as Vercel Functions) can serve the exact same trained weights via NumPy.
"""

from .config import ModelConfig
from .manifest import (
    MANIFEST_FILENAME,
    REQUIRED_ARTIFACTS,
    build_manifest,
    save_manifest,
    validate_manifest,
)
from .numpy_transformer import (
    NumPyEncoderDecoderTransformer,
    load_numpy_checkpoint,
    numpy_beam_search_decode,
    numpy_decode_with_attention,
    numpy_greedy_decode,
)
from .tokenizer import (
    CharacterTokenizer,
    SpecialTokens,
    normalize_source_text,
    normalize_target_text,
)

__all__ = [
    "ModelConfig",
    "SpecialTokens",
    "CharacterTokenizer",
    "normalize_source_text",
    "normalize_target_text",
    "NumPyEncoderDecoderTransformer",
    "load_numpy_checkpoint",
    "numpy_greedy_decode",
    "numpy_beam_search_decode",
    "numpy_decode_with_attention",
    "MANIFEST_FILENAME",
    "REQUIRED_ARTIFACTS",
    "build_manifest",
    "save_manifest",
    "validate_manifest",
]

try:
    from .decoding import beam_search_decode, decode_with_attention, greedy_decode
    from .transformer import (
        EncoderDecoderTransformer,
        PositionalEncoding,
        create_causal_mask,
        create_src_padding_mask,
        create_tgt_mask,
        load_model_checkpoint,
        save_model_checkpoint,
    )

    __all__.extend(
        [
            "PositionalEncoding",
            "EncoderDecoderTransformer",
            "create_src_padding_mask",
            "create_causal_mask",
            "create_tgt_mask",
            "save_model_checkpoint",
            "load_model_checkpoint",
            "greedy_decode",
            "beam_search_decode",
            "decode_with_attention",
        ]
    )
except ImportError:
    pass
