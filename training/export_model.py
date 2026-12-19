"""Verified multilingual artifact exporter for TranslitAI.

Exports into models/:
  - multilingual_transformer.pt
  - vocab.json
  - model_config.json
  - languages.json
  - evaluation.json
  - training_history.json
  - model_manifest.json (SHA-256 checksums + version fingerprint)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models import (
    CharacterTokenizer,
    EncoderDecoderTransformer,
    ModelConfig,
    greedy_decode,
    load_model_checkpoint,
    save_model_checkpoint,
)
from app.models.manifest import compute_sha256
from training.config import MODELS_DIR, MULTILINGUAL_SPECS


def export_multilingual_artifacts(
    model: EncoderDecoderTransformer,
    tokenizer: CharacterTokenizer,
    model_config: ModelConfig,
    evaluation_payload: dict[str, Any],
    history: dict[str, Any],
    trained_languages: list[str],
    dataset_stats: dict[str, Any],
    output_dir: Path = MODELS_DIR,
    model_version: str = "2.0.0-multilingual",
    device: str = "cpu",
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "multilingual_transformer.pt"
    vocab_path = output_dir / "vocab.json"
    config_path = output_dir / "model_config.json"
    langs_path = output_dir / "languages.json"
    eval_path = output_dir / "evaluation.json"
    hist_path = output_dir / "training_history.json"
    manifest_path = output_dir / "model_manifest.json"

    save_model_checkpoint(model, model_path)
    tokenizer.save(vocab_path)
    model_config.save(config_path)

    spec_map = {s.code: s for s in MULTILINGUAL_SPECS}
    languages_payload = {
        "model_version": model_version,
        "multilingual": True,
        "operational_languages": sorted(trained_languages),
        "languages": [
            {
                "code": code,
                "name": spec_map[code].name,
                "native_name": spec_map[code].native_name,
                "script": spec_map[code].script,
                "trained": True,
                "train_samples": dataset_stats.get(code, {}).get("counts", {}).get("train", 0),
                "valid_samples": dataset_stats.get(code, {}).get("counts", {}).get("valid", 0),
                "test_samples": dataset_stats.get(code, {}).get("counts", {}).get("test", 0),
            }
            for code in sorted(trained_languages)
            if code in spec_map
        ],
    }
    with langs_path.open("w", encoding="utf-8") as f:
        json.dump(languages_payload, f, indent=2, ensure_ascii=False)

    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2, ensure_ascii=False)

    with hist_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    artifacts_meta = {}
    for p in (model_path, vocab_path, config_path, langs_path, eval_path, hist_path):
        artifacts_meta[p.name] = {
            "size_bytes": p.stat().st_size,
            "sha256": compute_sha256(p),
        }

    manifest = {
        "schema_version": "2.0",
        "model_type": "multilingual_encoder_decoder_transformer",
        "model_version": model_version,
        "architecture_version": model_config.architecture_version,
        "language": "multilingual",
        "operational_languages": sorted(trained_languages),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "vocab": {
            "src_vocab_size": tokenizer.src_vocab_size,
            "tgt_vocab_size": tokenizer.tgt_vocab_size,
            "lowercase_source": tokenizer.lowercase_source,
        },
        "architecture": {
            "d_model": model_config.d_model,
            "n_heads": model_config.n_heads,
            "num_encoder_layers": model_config.num_encoder_layers,
            "num_decoder_layers": model_config.num_decoder_layers,
            "d_ff": model_config.d_ff,
            "max_seq_len": model_config.max_seq_len,
        },
        "artifacts": artifacts_meta,
    }
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Reload verification & smoke inference on EVERY trained language
    reloaded_tok = CharacterTokenizer.load(vocab_path)
    reloaded_cfg = ModelConfig.load(config_path)
    reloaded_model = load_model_checkpoint(model_path, config=reloaded_cfg, device=device)

    smoke_results: dict[str, dict[str, str]] = {}
    for code in sorted(trained_languages):
        spec = spec_map.get(code)
        probe = spec.sample_inputs[0] if spec else "namaste"
        src_ids = reloaded_tok.encode_source(
            probe,
            max_len=reloaded_cfg.max_seq_len,
            add_sos=True,
            add_eos=True,
            lang_code=code,
        )
        src_t = torch.tensor([src_ids], dtype=torch.long, device=device)
        pred_ids = greedy_decode(
            reloaded_model,
            src_t,
            src_pad_id=reloaded_tok.pad_id,
            sos_id=reloaded_tok.tgt_lang_token_id(code),
            eos_id=reloaded_tok.eos_id,
            max_len=reloaded_cfg.max_seq_len,
            device=device,
        )[0]
        pred_text = reloaded_tok.decode_target(pred_ids, strip_special=True)
        smoke_results[code] = {"input": probe, "output": pred_text}

    print(f"\n[EXPORT OK] Verified multilingual bundle saved to {output_dir}")
    print(f"  Parameters: {reloaded_model.count_parameters(False):,}")
    for code, res in smoke_results.items():
        print(f"  Smoke {code}: {res['input']} -> {res['output']}")
    return {
        "manifest": manifest,
        "smoke_results": smoke_results,
    }
