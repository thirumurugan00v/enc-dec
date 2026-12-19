"""Model artifact loader and lifecycle registry.

Loads each trained model strictly ONCE at application startup.
Never substitutes fake predictions or hardcoded dictionaries when artifacts are missing.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.models import (
    CharacterTokenizer,
    ModelConfig,
    load_numpy_checkpoint,
    validate_manifest,
)

try:
    import torch
    from app.models import load_model_checkpoint

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    load_model_checkpoint = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)


def resolve_device(preferred: str = "auto") -> str:
    """Select CUDA or CPU device safely (pure CPU string when PyTorch absent)."""
    if not TORCH_AVAILABLE:
        return "cpu"
    choice = preferred.strip().lower()
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        logger.warning("CUDA requested but not available; falling back to CPU.")
        return "cpu"
    if choice == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported MODEL_DEVICE value: {preferred!r}. Use 'auto', 'cpu', or 'cuda'.")


@dataclass
class LoadedModelBundle:
    language: str
    model: Any
    tokenizer: CharacterTokenizer
    config: ModelConfig
    device: Any
    total_parameters: int
    trainable_parameters: int
    artifacts_dir: Path
    backend: str = "pytorch"
    manifest: dict[str, Any] | None = None
    evaluation: dict[str, Any] | None = None
    training_history: dict[str, Any] | None = None


class ModelRegistry:
    """Holds loaded PyTorch transliteration models keyed by language code.

    Supports both:
    - Multilingual shared Transformer bundle (multilingual_transformer.pt + languages.json + model_manifest.json)
    - Legacy single-language Tamil bundle (tamil_transformer.pt + manifest.json)
    """

    REQUIRED_FILES = ("tamil_transformer.pt", "vocab.json", "model_config.json")
    MULTILINGUAL_REQUIRED_FILES = ("multilingual_transformer.pt", "vocab.json", "model_config.json")

    def __init__(self, models_dir: Path, preferred_device: str = "auto") -> None:
        self.models_dir = Path(models_dir)
        self.device = resolve_device(preferred_device)
        self._bundles: dict[str, LoadedModelBundle] = {}
        self._load_errors: dict[str, str] = {}
        self._missing_artifacts: dict[str, list[str]] = {}
        self._multilingual_loaded: bool = False

    def load_all(self) -> None:
        """Attempt to load available trained model artifacts once at startup."""
        self._bundles.clear()
        self._load_errors.clear()
        self._missing_artifacts.clear()
        self._multilingual_loaded = False

        multi_model_path = self.models_dir / "multilingual_transformer.pt"
        multi_npz_path = self.models_dir / "multilingual_weights.npz"
        if multi_model_path.is_file() or multi_npz_path.is_file():
            loaded_multi = self._load_multilingual_model()
            if loaded_multi:
                return
        self._load_tamil_model()

    def _load_multilingual_model(self) -> bool:
        model_path = self.models_dir / "multilingual_transformer.pt"
        npz_path = self.models_dir / "multilingual_weights.npz"
        vocab_path = self.models_dir / "vocab.json"
        config_path = self.models_dir / "model_config.json"
        langs_path = self.models_dir / "languages.json"
        eval_path = self.models_dir / "evaluation.json"
        history_path = self.models_dir / "training_history.json"
        manifest_path = self.models_dir / "model_manifest.json"

        weights_present = (TORCH_AVAILABLE and model_path.is_file()) or npz_path.is_file()
        missing = [p.name for p in (vocab_path, config_path) if not p.is_file()]
        if not weights_present:
            missing.insert(0, "multilingual_transformer.pt" if TORCH_AVAILABLE else "multilingual_weights.npz")
        if missing:
            self._missing_artifacts["ta"] = missing
            self._load_errors["ta"] = (
                f"Multilingual model artifacts incomplete in 'models/'. Missing: {', '.join(missing)}."
            )
            return False

        try:
            tokenizer = CharacterTokenizer.load(vocab_path)
            config = ModelConfig.load(config_path)

            if config.src_vocab_size != tokenizer.src_vocab_size:
                raise ValueError(
                    f"Source vocab size mismatch: model_config={config.src_vocab_size}, "
                    f"vocab.json={tokenizer.src_vocab_size}."
                )
            if config.tgt_vocab_size != tokenizer.tgt_vocab_size:
                raise ValueError(
                    f"Target vocab size mismatch: model_config={config.tgt_vocab_size}, "
                    f"vocab.json={tokenizer.tgt_vocab_size}."
                )

            manifest = self._read_optional_json(manifest_path)
            if manifest is not None:
                from app.models.manifest import compute_sha256

                for name, entry in manifest.get("artifacts", {}).items():
                    artifact_path = self.models_dir / name
                    if not artifact_path.is_file():
                        # Allow lean serverless bundle to omit .pt when verified .npz is present
                        if name == "multilingual_transformer.pt" and not TORCH_AVAILABLE and npz_path.is_file():
                            continue
                        raise ValueError(f"model_manifest.json references missing artifact '{name}'.")
                    expected_sha = entry.get("sha256")
                    if expected_sha and compute_sha256(artifact_path) != expected_sha:
                        raise ValueError(f"Checksum mismatch for '{name}' in model_manifest.json.")

            langs_data = self._read_optional_json(langs_path)
            if langs_data and isinstance(langs_data.get("operational_languages"), list):
                operational_langs = [str(c).lower() for c in langs_data["operational_languages"]]
            else:
                operational_langs = list(tokenizer.languages) or ["ta"]

            if TORCH_AVAILABLE and model_path.is_file():
                model = load_model_checkpoint(model_path, config=config, device=self.device)
                backend_name = "pytorch"
            else:
                model = load_numpy_checkpoint(npz_path, config=config)
                backend_name = "numpy"

            evaluation = self._read_optional_json(eval_path)
            training_history = self._read_optional_json(history_path)
            total_params = model.count_parameters(trainable_only=False)
            trainable_params = model.count_parameters(trainable_only=True)

            for lang_code in operational_langs:
                self._bundles[lang_code] = LoadedModelBundle(
                    language=lang_code,
                    model=model,
                    tokenizer=tokenizer,
                    config=config,
                    device=self.device,
                    total_parameters=total_params,
                    trainable_parameters=trainable_params,
                    artifacts_dir=self.models_dir,
                    backend=backend_name,
                    manifest=manifest,
                    evaluation=evaluation,
                    training_history=training_history,
                )

            self._multilingual_loaded = True
            logger.info(
                "Loaded multilingual Transformer (%s params, backend=%s) on device=%s for languages=%s.",
                f"{total_params:,}",
                backend_name,
                self.device,
                operational_langs,
            )
            return True
        except Exception as exc:
            msg = f"Failed to load multilingual model artifacts: {exc}"
            self._load_errors["ta"] = msg
            logger.exception(msg)
            return False

    def _load_tamil_model(self) -> None:
        lang = "ta"
        model_path = self.models_dir / "tamil_transformer.pt"
        vocab_path = self.models_dir / "vocab.json"
        config_path = self.models_dir / "model_config.json"
        eval_path = self.models_dir / "evaluation.json"
        history_path = self.models_dir / "training_history.json"

        missing = [
            p.name for p in (model_path, vocab_path, config_path) if not p.is_file()
        ]
        if missing:
            self._missing_artifacts[lang] = missing
            display_dir = self.models_dir.name or "models"
            msg = (
                f"Tamil model artifacts not found in '{display_dir}/'. "
                f"Missing: {', '.join(missing)}. "
                "Train the model in Google Colab (training/TranslitAI_Tamil_Training.ipynb) "
                "and export the artifacts to models/."
            )
            self._load_errors[lang] = msg
            logger.warning("%s (resolved path: %s)", msg, self.models_dir)
            return

        try:
            tokenizer = CharacterTokenizer.load(vocab_path)
            config = ModelConfig.load(config_path)

            if config.src_vocab_size != tokenizer.src_vocab_size:
                raise ValueError(
                    f"Source vocab size mismatch: model_config={config.src_vocab_size}, "
                    f"vocab.json={tokenizer.src_vocab_size}."
                )
            if config.tgt_vocab_size != tokenizer.tgt_vocab_size:
                raise ValueError(
                    f"Target vocab size mismatch: model_config={config.tgt_vocab_size}, "
                    f"vocab.json={tokenizer.tgt_vocab_size}."
                )

            manifest_ok, manifest_errors, manifest = validate_manifest(
                self.models_dir, config=config, tokenizer=tokenizer, verify_checksums=True
            )
            if not manifest_ok:
                raise ValueError(
                    "Model manifest validation failed: " + "; ".join(manifest_errors)
                )

            model = load_model_checkpoint(model_path, config=config, device=self.device)
            evaluation = self._read_optional_json(eval_path)
            training_history = self._read_optional_json(history_path)

            bundle = LoadedModelBundle(
                language=lang,
                model=model,
                tokenizer=tokenizer,
                config=config,
                device=self.device,
                total_parameters=model.count_parameters(trainable_only=False),
                trainable_parameters=model.count_parameters(trainable_only=True),
                artifacts_dir=self.models_dir,
                manifest=manifest,
                evaluation=evaluation,
                training_history=training_history,
            )
            self._bundles[lang] = bundle
            logger.info(
                "Loaded Tamil Transformer model (%s params) on device=%s.",
                f"{bundle.total_parameters:,}",
                self.device,
            )
        except Exception as exc:
            msg = f"Failed to load Tamil model artifacts: {exc}"
            self._load_errors[lang] = msg
            logger.exception(msg)

    @staticmethod
    def _read_optional_json(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("Could not parse optional JSON file %s: %s", path, exc)
            return None

    def register_bundle(self, bundle: LoadedModelBundle) -> None:
        """Manually register a loaded model bundle (useful in automated tests)."""
        self._bundles[bundle.language] = bundle
        self._load_errors.pop(bundle.language, None)
        self._missing_artifacts.pop(bundle.language, None)

    def get_bundle(self, language_code: str) -> LoadedModelBundle | None:
        return self._bundles.get(language_code)

    def is_operational(self, language_code: str) -> bool:
        return language_code in self._bundles

    def operational_languages(self) -> list[str]:
        return sorted(self._bundles.keys())

    def has_any_model(self) -> bool:
        return bool(self._bundles)

    def get_load_error(self, language_code: str) -> str | None:
        return self._load_errors.get(language_code)

    def get_missing_artifacts(self, language_code: str) -> list[str]:
        return list(self._missing_artifacts.get(language_code, []))

    def get_evaluation(self, language_code: str = "ta") -> dict[str, Any] | None:
        if self._bundles:
            bundle = self._bundles.get(language_code) or next(iter(self._bundles.values()))
            if bundle.evaluation is not None:
                return bundle.evaluation
        eval_path = self.models_dir / "evaluation.json"
        if eval_path.is_file():
            return self._read_optional_json(eval_path)
        return None

    def get_training_history(self, language_code: str = "ta") -> dict[str, Any] | None:
        if self._bundles:
            bundle = self._bundles.get(language_code) or next(iter(self._bundles.values()))
            if bundle.training_history is not None:
                return bundle.training_history
        history_path = self.models_dir / "training_history.json"
        if history_path.is_file():
            return self._read_optional_json(history_path)
        return None

    def is_multilingual(self) -> bool:
        return self._multilingual_loaded
