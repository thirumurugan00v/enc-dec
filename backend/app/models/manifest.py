"""Versioned model artifact manifest with SHA-256 integrity checks.

Ensures tamil_transformer.pt, vocab.json, model_config.json, and evaluation.json
all belong to the exact same trained model export.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ModelConfig
from .tokenizer import CharacterTokenizer

MANIFEST_FILENAME = "manifest.json"
REQUIRED_ARTIFACTS = (
    "tamil_transformer.pt",
    "vocab.json",
    "model_config.json",
    "evaluation.json",
)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    artifacts_dir: Path,
    config: ModelConfig,
    tokenizer: CharacterTokenizer,
    model_version: str = "1.0.0",
    files: tuple[str, ...] = REQUIRED_ARTIFACTS,
) -> dict[str, Any]:
    """Generate a manifest dictionary with checksums and architecture metadata."""
    artifacts_dir = Path(artifacts_dir)
    file_entries: dict[str, dict[str, Any]] = {}
    for name in files:
        path = artifacts_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Cannot build manifest: missing artifact '{name}'.")
        file_entries[name] = {
            "size_bytes": path.stat().st_size,
            "sha256": compute_sha256(path),
        }

    # Optional training history file if present
    hist_path = artifacts_dir / "training_history.json"
    if hist_path.is_file():
        file_entries["training_history.json"] = {
            "size_bytes": hist_path.stat().st_size,
            "sha256": compute_sha256(hist_path),
        }

    return {
        "schema_version": "1.0",
        "model_version": model_version,
        "architecture_version": config.architecture_version,
        "language": config.language,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "vocab": {
            "src_vocab_size": tokenizer.src_vocab_size,
            "tgt_vocab_size": tokenizer.tgt_vocab_size,
            "lowercase_source": tokenizer.lowercase_source,
        },
        "architecture": {
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "num_encoder_layers": config.num_encoder_layers,
            "num_decoder_layers": config.num_decoder_layers,
            "d_ff": config.d_ff,
            "max_seq_len": config.max_seq_len,
        },
        "artifacts": file_entries,
    }


def save_manifest(manifest: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def validate_manifest(
    artifacts_dir: Path,
    config: ModelConfig,
    tokenizer: CharacterTokenizer,
    verify_checksums: bool = True,
) -> tuple[bool, list[str], dict[str, Any] | None]:
    """Validate manifest.json against artifacts present in artifacts_dir.

    Returns:
        (is_valid, error_messages, manifest_dict_or_none)
    """
    artifacts_dir = Path(artifacts_dir)
    manifest_path = artifacts_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return True, [], None  # Manifest is optional for backwards compatibility

    try:
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as exc:
        return False, [f"Invalid manifest.json JSON format: {exc}"], None

    errors: list[str] = []

    if manifest.get("language") != config.language:
        errors.append(
            f"Manifest language mismatch: manifest={manifest.get('language')!r}, "
            f"config={config.language!r}."
        )
    if manifest.get("architecture_version") != config.architecture_version:
        errors.append(
            f"Architecture version mismatch: manifest={manifest.get('architecture_version')!r}, "
            f"config={config.architecture_version!r}."
        )

    vocab_meta = manifest.get("vocab", {})
    if vocab_meta.get("src_vocab_size") != tokenizer.src_vocab_size:
        errors.append(
            f"Manifest src_vocab_size mismatch: manifest={vocab_meta.get('src_vocab_size')}, "
            f"tokenizer={tokenizer.src_vocab_size}."
        )
    if vocab_meta.get("tgt_vocab_size") != tokenizer.tgt_vocab_size:
        errors.append(
            f"Manifest tgt_vocab_size mismatch: manifest={vocab_meta.get('tgt_vocab_size')}, "
            f"tokenizer={tokenizer.tgt_vocab_size}."
        )

    arch_meta = manifest.get("architecture", {})
    for key in ("d_model", "n_heads", "num_encoder_layers", "num_decoder_layers", "d_ff", "max_seq_len"):
        expected = getattr(config, key)
        if key in arch_meta and arch_meta[key] != expected:
            errors.append(
                f"Manifest architecture.{key} mismatch: manifest={arch_meta[key]}, config={expected}."
            )

    if verify_checksums:
        for name, entry in manifest.get("artifacts", {}).items():
            path = artifacts_dir / name
            if not path.is_file():
                errors.append(f"Manifest references missing artifact '{name}'.")
                continue
            expected_sha = entry.get("sha256")
            if expected_sha:
                actual_sha = compute_sha256(path)
                if actual_sha != expected_sha:
                    errors.append(
                        f"Checksum mismatch for '{name}' — artifact does not match manifest.json."
                    )

    return len(errors) == 0, errors, manifest
