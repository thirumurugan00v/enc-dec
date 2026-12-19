"""Unified, verified model export pipeline for TranslitAI.

Exports and verifies a complete, version-locked artifact bundle:
  - tamil_transformer.pt   (weights-only PyTorch state_dict)
  - vocab.json             (source & target character vocabularies)
  - model_config.json      (exact architecture hyperparameters)
  - evaluation.json        (measured held-out test metrics)
  - training_history.json  (optional epoch loss history)
  - manifest.json          (SHA-256 checksums & version fingerprint)

After exporting, reloads the model from disk, validates manifest integrity,
and executes a real inference smoke check.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.models import (
    CharacterTokenizer,
    MANIFEST_FILENAME,
    ModelConfig,
    REQUIRED_ARTIFACTS,
    build_manifest,
    greedy_decode,
    load_model_checkpoint,
    save_manifest,
    save_model_checkpoint,
    validate_manifest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPORT_DIR = PROJECT_ROOT / "models"


def export_model_bundle(
    checkpoint_path: Path,
    vocab_path: Path,
    config_path: Path,
    evaluation_path: Path,
    output_dir: Path = DEFAULT_EXPORT_DIR,
    history_path: Path | None = None,
    model_version: str = "1.0.0",
    sample_input: str = "vanakkam",
    device: str = "cpu",
) -> dict[str, Any]:
    """Load, verify, export, reload-test, and manifest a trained model bundle."""
    checkpoint_path = Path(checkpoint_path)
    vocab_path = Path(vocab_path)
    config_path = Path(config_path)
    evaluation_path = Path(evaluation_path)
    output_dir = Path(output_dir)

    for label, p in (
        ("checkpoint", checkpoint_path),
        ("vocab", vocab_path),
        ("config", config_path),
        ("evaluation", evaluation_path),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Required {label} file not found: {p}")

    tokenizer = CharacterTokenizer.load(vocab_path)
    config = ModelConfig.load(config_path)

    if config.src_vocab_size != tokenizer.src_vocab_size:
        raise ValueError(
            f"Vocab mismatch: config.src_vocab_size={config.src_vocab_size} vs "
            f"vocab.src_vocab_size={tokenizer.src_vocab_size}."
        )
    if config.tgt_vocab_size != tokenizer.tgt_vocab_size:
        raise ValueError(
            f"Vocab mismatch: config.tgt_vocab_size={config.tgt_vocab_size} vs "
            f"vocab.tgt_vocab_size={tokenizer.tgt_vocab_size}."
        )

    with evaluation_path.open("r", encoding="utf-8") as f:
        eval_data = json.load(f)
    if not isinstance(eval_data, dict):
        raise ValueError("evaluation.json must contain a JSON object.")

    # Load weights strictly (supports direct state_dict or wrapped training checkpoint)
    torch_device = torch.device(device)
    model = load_model_checkpoint(checkpoint_path, config=config, device=torch_device)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_model = output_dir / "tamil_transformer.pt"
    out_vocab = output_dir / "vocab.json"
    out_config = output_dir / "model_config.json"
    out_eval = output_dir / "evaluation.json"

    save_model_checkpoint(model, out_model)
    tokenizer.save(out_vocab)
    config.save(out_config)
    if evaluation_path.resolve() != out_eval.resolve():
        shutil.copy2(evaluation_path, out_eval)

    if history_path is not None and Path(history_path).is_file():
        out_hist = output_dir / "training_history.json"
        if Path(history_path).resolve() != out_hist.resolve():
            shutil.copy2(history_path, out_hist)

    manifest = build_manifest(
        artifacts_dir=output_dir,
        config=config,
        tokenizer=tokenizer,
        model_version=model_version,
        files=REQUIRED_ARTIFACTS,
    )
    save_manifest(manifest, output_dir / MANIFEST_FILENAME)

    # Reload verification from exported files
    reloaded_tok = CharacterTokenizer.load(out_vocab)
    reloaded_cfg = ModelConfig.load(out_config)
    is_valid, errors, _ = validate_manifest(
        output_dir, reloaded_cfg, reloaded_tok, verify_checksums=True
    )
    if not is_valid:
        raise RuntimeError(f"Exported manifest validation failed: {'; '.join(errors)}")

    reloaded_model = load_model_checkpoint(out_model, config=reloaded_cfg, device=torch_device)

    # Smoke test real inference
    src_ids = reloaded_tok.encode_source(
        sample_input, max_len=reloaded_cfg.max_seq_len, add_sos=True, add_eos=True
    )
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=torch_device)
    pred_ids = greedy_decode(
        reloaded_model,
        src_tensor,
        src_pad_id=reloaded_tok.pad_id,
        sos_id=reloaded_tok.sos_id,
        eos_id=reloaded_tok.eos_id,
        max_len=reloaded_cfg.max_seq_len,
        device=torch_device,
    )[0]
    sample_output = reloaded_tok.decode_target(pred_ids, strip_special=True)

    report = {
        "status": "success",
        "output_dir": str(output_dir),
        "model_version": model_version,
        "parameters": reloaded_model.count_parameters(trainable_only=False),
        "artifacts": list(manifest["artifacts"].keys()) + [MANIFEST_FILENAME],
        "smoke_test_input": sample_input,
        "smoke_test_output": sample_output,
        "manifest_verified": True,
    }
    print("[OK] Model bundle exported and verified:")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export and verify a trained TranslitAI model bundle into models/."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best trained .pt checkpoint.")
    parser.add_argument("--vocab", type=Path, required=True, help="Path to vocab.json.")
    parser.add_argument("--config", type=Path, required=True, help="Path to model_config.json.")
    parser.add_argument("--evaluation", type=Path, required=True, help="Path to evaluation.json.")
    parser.add_argument("--history", type=Path, default=None, help="Optional path to training_history.json.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EXPORT_DIR, help="Destination models directory.")
    parser.add_argument("--version", default="1.0.0", help="Model version string for manifest.json.")
    parser.add_argument("--sample-input", default="vanakkam", help="Smoke-test Romanized input.")
    parser.add_argument("--device", default="cpu", help="Device for reload verification (cpu/cuda).")
    args = parser.parse_args()

    try:
        export_model_bundle(
            checkpoint_path=args.checkpoint,
            vocab_path=args.vocab,
            config_path=args.config,
            evaluation_path=args.evaluation,
            output_dir=args.output_dir,
            history_path=args.history,
            model_version=args.version,
            sample_input=args.sample_input,
            device=args.device,
        )
    except Exception as exc:
        print(f"[ERROR] Export failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
