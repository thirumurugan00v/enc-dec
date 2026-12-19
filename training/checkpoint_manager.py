"""Resumable checkpoint management for local Transformer training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from app.models import EncoderDecoderTransformer, save_model_checkpoint


class CheckpointManager:
    """Manages latest resumable checkpoint and best weights-only checkpoint."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.latest_path = self.checkpoint_dir / "checkpoint_latest.pt"
        self.best_weights_path = self.checkpoint_dir / "best_multilingual_transformer.pt"

    def save_latest(
        self,
        epoch: int,
        model: EncoderDecoderTransformer,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        best_val_loss: float,
        patience_counter: int,
        history: dict[str, Any],
    ) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "patience_counter": patience_counter,
                "history": history,
            },
            self.latest_path,
        )

    def save_best_weights(self, model: EncoderDecoderTransformer) -> None:
        save_model_checkpoint(model, self.best_weights_path)

    def load_latest(
        self,
        model: EncoderDecoderTransformer,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        device: torch.device,
    ) -> dict[str, Any] | None:
        if not self.latest_path.is_file():
            return None
        ckpt = torch.load(self.latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        return ckpt
