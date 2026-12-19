"""Autonomous local end-to-end multilingual TranslitAI training pipeline.

Usage:
    backend\\.venv\\Scripts\\python.exe training\\train_multilingual.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models import (
    CharacterTokenizer,
    EncoderDecoderTransformer,
    ModelConfig,
    load_model_checkpoint,
)
from training.checkpoint_manager import CheckpointManager
from training.config import (
    CHECKPOINTS_DIR,
    MODELS_DIR,
    MULTILINGUAL_SPECS,
    build_auto_config,
    detect_hardware,
    print_hardware_report,
)
from training.dataset_loader import (
    MultilingualTransliterationDataset,
    build_language_balanced_items,
    load_all_languages,
    make_collate_fn,
)
from training.evaluate import evaluate_multilingual_model
from training.export_model import export_multilingual_artifacts
from training.trainer import TransformerTrainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups similar-length words into batches to cut padding compute ~2x on CPU."""

    def __init__(self, items: list[tuple[str, str, str]], batch_size: int, seed: int = 42) -> None:
        self.lengths = [len(src) + len(tgt) for _, src, tgt in items]
        self.batch_size = batch_size
        self.seed = seed
        self._epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        # Add small random noise so identical lengths remix across epochs
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i] + rng.random() * 2.5)
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TranslitAI multilingual Transformer locally.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--max-train-per-lang", type=int, default=None, help="Override max train samples per language.")
    parser.add_argument("--cap-cached-per-lang", type=int, default=None, help="Subsample cached train splits in-memory for faster local training.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming checkpoint.")
    parser.add_argument("--only-cached", action="store_true", help="Train strictly on languages already cached in datasets/processed/.")
    parser.add_argument("--eval-samples", type=int, default=None, help="Test samples evaluated per language.")
    args = parser.parse_args()

    hw = detect_hardware()
    cfg = build_auto_config(hw)
    if args.epochs is not None:
        cfg.num_epochs = args.epochs
    if args.max_train_per_lang is not None:
        cfg.max_train_per_lang = args.max_train_per_lang
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.eval_samples is not None:
        cfg.eval_samples_per_lang = args.eval_samples

    print_hardware_report(hw, cfg)
    set_seed(cfg.seed)

    if args.only_cached:
        from training.config import PROCESSED_DIR
        active_specs = tuple(
            s for s in MULTILINGUAL_SPECS
            if (PROCESSED_DIR / s.code / "train.jsonl").is_file()
            and (PROCESSED_DIR / s.code / "valid.jsonl").is_file()
            and (PROCESSED_DIR / s.code / "test.jsonl").is_file()
        )
        print(f"\n[STEP 1/5] Using {len(active_specs)} locally cached language dataset(s) (--only-cached)...")
    else:
        active_specs = MULTILINGUAL_SPECS
        print("\n[STEP 1/5] Downloading & preprocessing all 9 Aksharantar language datasets...")

    train_by_lang, valid_by_lang, test_by_lang, dataset_stats = load_all_languages(
        specs=active_specs,
        max_train_per_lang=cfg.max_train_per_lang,
        max_valid_per_lang=cfg.max_valid_per_lang,
        max_test_per_lang=cfg.max_test_per_lang,
        max_char_len=cfg.max_seq_len - 4,
        seed=cfg.seed,
        keep_raw_zip=cfg.keep_raw_zips,
    )

    trained_languages = sorted(train_by_lang.keys())
    if not trained_languages:
        raise RuntimeError("No language datasets were successfully prepared!")
    if args.cap_cached_per_lang is not None:
        cap_rng = random.Random(cfg.seed)
        for lc in trained_languages:
            if len(train_by_lang[lc]) > args.cap_cached_per_lang:
                pairs_copy = list(train_by_lang[lc])
                cap_rng.shuffle(pairs_copy)
                train_by_lang[lc] = pairs_copy[: args.cap_cached_per_lang]
    print(f"\n[OK] Prepared {len(trained_languages)} language(s): {', '.join(trained_languages)}")

    print("\n[STEP 2/5] Building shared multilingual character vocabulary...")
    tokenizer = CharacterTokenizer(
        lowercase_source=True,
        language="multilingual",
        languages=trained_languages,
    )
    tokenizer.fit(
        src_texts=(src for pairs in train_by_lang.values() for src, _ in pairs),
        tgt_texts=(tgt for pairs in train_by_lang.values() for _, tgt in pairs),
        languages=trained_languages,
    )
    print(
        f"[OK] Shared vocab ready: src={tokenizer.src_vocab_size} tokens | "
        f"tgt={tokenizer.tgt_vocab_size} tokens | langs={trained_languages}"
    )

    print("\n[STEP 3/5] Preparing balanced DataLoaders & initializing Transformer...")
    train_items = build_language_balanced_items(train_by_lang, seed=cfg.seed)
    valid_items = [(lang, src, tgt) for lang, pairs in valid_by_lang.items() for src, tgt in pairs]
    print(f"[OK] Balanced train items: {len(train_items):,} | valid items: {len(valid_items):,}")

    collate = make_collate_fn(pad_id=tokenizer.pad_id)
    train_batch_sampler = LengthBucketBatchSampler(train_items, batch_size=cfg.batch_size, seed=cfg.seed)
    train_loader = DataLoader(
        MultilingualTransliterationDataset(train_items, tokenizer, max_seq_len=cfg.max_seq_len),
        batch_sampler=train_batch_sampler,
        num_workers=cfg.num_workers,
        collate_fn=collate,
    )
    valid_loader = DataLoader(
        MultilingualTransliterationDataset(valid_items, tokenizer, max_seq_len=cfg.max_seq_len),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate,
    )

    model_config = ModelConfig(
        src_vocab_size=tokenizer.src_vocab_size,
        tgt_vocab_size=tokenizer.tgt_vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        num_encoder_layers=cfg.num_encoder_layers,
        num_decoder_layers=cfg.num_decoder_layers,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
        max_seq_len=cfg.max_seq_len,
        pad_id=tokenizer.pad_id,
        sos_id=tokenizer.sos_id,
        eos_id=tokenizer.eos_id,
        unk_id=tokenizer.unk_id,
        language="multilingual",
    )
    model = EncoderDecoderTransformer(model_config).to(cfg.device)
    print(f"[OK] Initialized custom Encoder–Decoder Transformer ({model.count_parameters(False):,} parameters)")

    print("\n[STEP 4/5] Training custom multilingual Transformer...")
    ckpt_manager = CheckpointManager(CHECKPOINTS_DIR)
    trainer = TransformerTrainer(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        pad_id=tokenizer.pad_id,
        config=cfg,
        checkpoint_manager=ckpt_manager,
    )
    train_result = trainer.train(resume=not args.no_resume)

    print("\n[STEP 5/5] Evaluating best checkpoint on held-out test sets & exporting...")
    best_model = load_model_checkpoint(
        ckpt_manager.best_weights_path, config=model_config, device=cfg.device
    )
    evaluation_payload = evaluate_multilingual_model(
        model=best_model,
        tokenizer=tokenizer,
        test_by_lang=test_by_lang,
        max_seq_len=cfg.max_seq_len,
        eval_samples_per_lang=cfg.eval_samples_per_lang,
        batch_size=64,
        device=cfg.device,
    )
    evaluation_payload["training_info"] = {
        "hardware": hw["device"],
        "cpu_cores": hw["cpu_cores"],
        "total_train_items": len(train_items),
        "total_valid_items": len(valid_items),
        "max_train_per_lang": cfg.max_train_per_lang,
        "epochs_completed": train_result["epochs_completed"],
        "best_val_loss": train_result["best_val_loss"],
        "total_train_seconds": train_result["total_train_seconds"],
        "batch_size": cfg.batch_size,
        "learning_rate": cfg.learning_rate,
        "languages": trained_languages,
    }

    export_info = export_multilingual_artifacts(
        model=best_model,
        tokenizer=tokenizer,
        model_config=model_config,
        evaluation_payload=evaluation_payload,
        history=train_result["history"],
        trained_languages=trained_languages,
        dataset_stats=dataset_stats,
        output_dir=MODELS_DIR,
        model_version=cfg.model_version,
        device=cfg.device,
    )

    summary_path = PROJECT_ROOT / "training" / "last_run_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "hardware": hw,
                "config": cfg.to_dict(),
                "evaluation": evaluation_payload,
                "smoke_results": export_info["smoke_results"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[COMPLETE] Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
