"""PyTorch training loop with AdamW, warmup cosine LR, clipping, AMP, and early stopping."""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from app.models import EncoderDecoderTransformer
from training.checkpoint_manager import CheckpointManager
from training.config import TrainingConfig


class TransformerTrainer:
    """Trains a custom Encoder–Decoder Transformer with teacher forcing."""

    def __init__(
        self,
        model: EncoderDecoderTransformer,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        pad_id: int,
        config: TrainingConfig,
        checkpoint_manager: CheckpointManager,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.pad_id = pad_id
        self.config = config
        self.ckpt = checkpoint_manager
        self.device = torch.device(config.device)

        self.criterion = nn.CrossEntropyLoss(
            ignore_index=pad_id, label_smoothing=config.label_smoothing
        )
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.98),
        )

        total_steps = max(1, config.num_epochs * len(train_loader))
        warmup_steps = max(1, int(0.06 * total_steps))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.use_amp = config.use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _run_epoch(self, loader: DataLoader, training: bool, epoch_idx: int) -> float:
        self.model.train() if training else self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        label = f"Ep {epoch_idx:02d} {'train' if training else 'valid'}"
        pbar = tqdm(loader, desc=label, unit="batch", leave=False)

        ctx = torch.enable_grad() if training else torch.inference_mode()
        with ctx:
            for src, tgt in pbar:
                src = src.to(self.device, non_blocking=self.use_amp)
                tgt = tgt.to(self.device, non_blocking=self.use_amp)
                tgt_in = tgt[:, :-1]
                tgt_out = tgt[:, 1:]

                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.model(src, tgt_in)
                    loss = self.criterion(
                        logits.reshape(-1, logits.size(-1)),
                        tgt_out.reshape(-1),
                    )

                if training:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.scheduler.step()

                non_pad = int((tgt_out != self.pad_id).sum().item())
                total_loss += float(loss.item()) * max(1, non_pad)
                total_tokens += max(1, non_pad)
                pbar.set_postfix(loss=f"{loss.item():.3f}")

        return total_loss / max(1, total_tokens)

    def train(self, resume: bool = True) -> dict[str, Any]:
        history: dict[str, Any] = {
            "epochs": [],
            "train_loss": [],
            "val_loss": [],
            "learning_rates": [],
            "epoch_seconds": [],
        }
        start_epoch = 1
        best_val_loss = float("inf")
        patience_counter = 0

        if resume:
            ckpt = self.ckpt.load_latest(self.model, self.optimizer, self.scheduler, self.device)
            if ckpt is not None:
                start_epoch = int(ckpt["epoch"]) + 1
                best_val_loss = float(ckpt["best_val_loss"])
                patience_counter = int(ckpt["patience_counter"])
                history = ckpt["history"]
                print(f"[RESUME] Loaded checkpoint at epoch {start_epoch - 1} (best_val_loss={best_val_loss:.4f})")

        total_start = time.time()
        for epoch in range(start_epoch, self.config.num_epochs + 1):
            ep_start = time.time()
            train_loss = self._run_epoch(self.train_loader, training=True, epoch_idx=epoch)
            val_loss = self._run_epoch(self.valid_loader, training=False, epoch_idx=epoch)
            ep_secs = time.time() - ep_start
            curr_lr = self.optimizer.param_groups[0]["lr"]

            history["epochs"].append(epoch)
            history["train_loss"].append(round(train_loss, 6))
            history["val_loss"].append(round(val_loss, 6))
            history["learning_rates"].append(curr_lr)
            history["epoch_seconds"].append(round(ep_secs, 2))

            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                patience_counter = 0
                self.ckpt.save_best_weights(self.model)
            else:
                patience_counter += 1

            self.ckpt.save_latest(
                epoch=epoch,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                best_val_loss=best_val_loss,
                patience_counter=patience_counter,
                history=history,
            )

            tag = " [BEST]" if improved else ""
            print(
                f"Epoch {epoch:02d}/{self.config.num_epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"lr={curr_lr:.2e} | time={ep_secs:.1f}s{tag}",
                flush=True,
            )

            if patience_counter >= self.config.early_stop_patience:
                print(
                    f"[EARLY STOP] No validation improvement for {patience_counter} epochs.",
                    flush=True,
                )
                break

        total_secs = time.time() - total_start
        print(
            f"[DONE] Training finished in {total_secs / 60.0:.2f} min | "
            f"best_val_loss={best_val_loss:.4f} | epochs={len(history['epochs'])}",
            flush=True,
        )
        return {
            "history": history,
            "best_val_loss": round(best_val_loss, 6),
            "total_train_seconds": round(total_secs, 2),
            "epochs_completed": len(history["epochs"]),
        }
