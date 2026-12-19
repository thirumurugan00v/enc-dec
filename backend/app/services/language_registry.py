"""Catalog of supported and planned Indian languages.

A language is marked operational ONLY when its trained PyTorch model
artifacts are actually loaded in ModelRegistry.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageSpec:
    code: str
    name: str
    native_name: str
    script: str
    aliases: tuple[str, ...]
    planned_model_prefix: str | None
    description: str


LANGUAGE_CATALOG: tuple[LanguageSpec, ...] = (
    LanguageSpec(
        code="ta",
        name="Tamil",
        native_name="தமிழ்",
        script="Tamil",
        aliases=("ta", "tam", "tamil"),
        planned_model_prefix="tamil",
        description="Initial target language trained on AI4Bharat Aksharantar (Tamil).",
    ),
    LanguageSpec(
        code="hi",
        name="Hindi",
        native_name="हिन्दी",
        script="Devanagari",
        aliases=("hi", "hin", "hindi"),
        planned_model_prefix=None,
        description="Planned future support using the same Transformer architecture.",
    ),
    LanguageSpec(
        code="te",
        name="Telugu",
        native_name="తెలుగు",
        script="Telugu",
        aliases=("te", "tel", "telugu"),
        planned_model_prefix=None,
        description="Planned future support using the same Transformer architecture.",
    ),
    LanguageSpec(
        code="ml",
        name="Malayalam",
        native_name="മലയാളം",
        script="Malayalam",
        aliases=("ml", "mal", "malayalam"),
        planned_model_prefix=None,
        description="Planned future support using the same Transformer architecture.",
    ),
    LanguageSpec(
        code="kn",
        name="Kannada",
        native_name="ಕನ್ನಡ",
        script="Kannada",
        aliases=("kn", "kan", "kannada"),
        planned_model_prefix=None,
        description="Planned future support using the same Transformer architecture.",
    ),
    LanguageSpec(
        code="bn",
        name="Bengali",
        native_name="বাংলা",
        script="Bengali",
        aliases=("bn", "ben", "bengali"),
        planned_model_prefix=None,
        description="Planned future support using the same Transformer architecture.",
    ),
    LanguageSpec(
        code="gu",
        name="Gujarati",
        native_name="ગુજરાતી",
        script="Gujarati",
        aliases=("gu", "guj", "gujarati"),
        planned_model_prefix=None,
        description="Planned future support using the same Transformer architecture.",
    ),
    LanguageSpec(
        code="mr",
        name="Marathi",
        native_name="मराठी",
        script="Devanagari",
        aliases=("mr", "mar", "marathi"),
        planned_model_prefix=None,
        description="Planned future support using the same Transformer architecture.",
    ),
    LanguageSpec(
        code="pa",
        name="Punjabi",
        native_name="ਪੰਜਾਬੀ",
        script="Gurmukhi",
        aliases=("pa", "pan", "punjabi"),
        planned_model_prefix=None,
        description="Planned future support using the same Transformer architecture.",
    ),
)

_ALIAS_MAP: dict[str, LanguageSpec] = {
    alias: spec for spec in LANGUAGE_CATALOG for alias in spec.aliases
}


def resolve_language_code(language: str) -> str | None:
    """Resolve user-supplied language code or name to canonical ISO code."""
    if not language:
        return None
    spec = _ALIAS_MAP.get(language.strip().lower())
    return spec.code if spec else None


def get_language_spec(code: str) -> LanguageSpec | None:
    resolved = resolve_language_code(code)
    if not resolved:
        return None
    for spec in LANGUAGE_CATALOG:
        if spec.code == resolved:
            return spec
    return None
