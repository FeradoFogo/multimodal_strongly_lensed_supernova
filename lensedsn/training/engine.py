from __future__ import annotations

import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from lensedsn.training.callbacks import CheckpointManager, EarlyStopping, ExponentialMovingAverage
from lensedsn.training.metrics import binary_metrics, history_row, tune_threshold


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: torch.nn.Module,
        device: torch.device,
        run_dir: str | Path,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
        max_epochs: int = 30,
        grad_clip: float | None = None,
        amp: bool = True,
        early_stopping_metric: str = "auprc",
        early_stopping_mode: str = "max",
        early_stopping_patience: int = 10,
        ema_decay: float | None = None,
        threshold_metric: str = "f1",
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.scheduler = scheduler
        self.max_epochs = max_epochs
        self.grad_clip = grad_clip
        self.amp = amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=True) if self.amp else None
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.threshold_metric = threshold_metric

        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            mode=early_stopping_mode,
        )
        self.checkpoints = CheckpointManager(self.run_dir / "checkpoints")
        self.ema = ExponentialMovingAverage(model, decay=ema_decay) if ema_decay is not None else None
        self.early_stopping_metric = early_stopping_metric

        self.best_metric = -np.inf if early_stopping_mode == "max" else np.inf
        self.best_threshold = 0.5
        self.history: list[dict[str, Any]] = []

    def _move_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                out[key] = value.to(self.device)
            else:
                out[key] = value
        return out

    def train_one_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        losses = []
        for batch in loader:
            batch = self._move_batch(batch)
            self.optimizer.zero_grad(set_to_none=True)
            amp_context = torch.amp.autocast("cuda", enabled=True) if self.amp else nullcontext()
            with amp_context:
                logits = self.model(batch)
                loss = self.criterion(logits, batch["target"])

            if self.amp and self.scaler is not None:
                self.scaler.scale(loss).backward()
                if self.grad_clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            if self.ema is not None:
                self.ema.update(self.model)

            losses.append(loss.detach().item())
        return float(np.mean(losses)) if losses else float("nan")

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, use_ema: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
        original_state = None
        if use_ema and self.ema is not None:
            original_state = deepcopy(self.model.state_dict())
            self.ema.copy_to(self.model)

        self.model.eval()
        losses = []
        probs_list = []
        targets_list = []

        for batch in loader:
            batch = self._move_batch(batch)
            logits = self.model(batch)
            loss = self.criterion(logits, batch["target"])
            probs = torch.sigmoid(logits)
            losses.append(loss.detach().item())
            probs_list.append(probs.detach().cpu())
            targets_list.append(batch["target"].detach().cpu())

        if original_state is not None:
            self.model.load_state_dict(original_state)

        loss_value = float(np.mean(losses)) if losses else float("nan")
        probs = torch.cat(probs_list).numpy() if probs_list else np.array([])
        targets = torch.cat(targets_list).numpy() if targets_list else np.array([])
        return loss_value, probs, targets

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> pd.DataFrame:
        for epoch in range(1, self.max_epochs + 1):
            train_loss = self.train_one_epoch(train_loader)
            val_loss, val_prob, val_true = self.evaluate(val_loader, use_ema=self.ema is not None)

            threshold, tuned_metrics = tune_threshold(val_true, val_prob, metric_name=self.threshold_metric)
            fixed_metrics = binary_metrics(val_true, val_prob, threshold=0.5)

            row = history_row(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                metrics={
                    **{f"fixed_{k}": v for k, v in fixed_metrics.items()},
                    **{f"tuned_{k}": v for k, v in tuned_metrics.items()},
                    "best_threshold_epoch": threshold,
                },
            )
            self.history.append(row)

            monitor_value = tuned_metrics.get(self.early_stopping_metric, np.nan)
            improved = False
            if np.isnan(monitor_value):
                improved = False
            elif monitor_value > self.best_metric:
                self.best_metric = float(monitor_value)
                self.best_threshold = float(threshold)
                improved = True

            if improved:
                self.checkpoints.save(
                    self.model,
                    self.optimizer,
                    epoch=epoch,
                    best_metric=self.best_metric,
                    extra={"best_threshold": self.best_threshold},
                )

            if self.scheduler is not None:
                self.scheduler.step()

            stop = self.early_stopping.step(float(monitor_value) if not np.isnan(monitor_value) else -np.inf)
            if stop:
                break

        history_df = pd.DataFrame(self.history)
        history_df.to_csv(self.run_dir / "history.csv", index=False)
        self._plot_history(history_df)
        return history_df

    def load_best_checkpoint(self) -> dict[str, Any]:
        payload = torch.load(self.checkpoints.best_path, map_location=self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        return payload

    def final_evaluate(self, loader: DataLoader, split_name: str = "test") -> dict[str, Any]:
        payload = self.load_best_checkpoint()
        loss_value, probs, targets = self.evaluate(loader, use_ema=False)
        metrics = binary_metrics(targets, probs, threshold=float(payload["extra"].get("best_threshold", self.best_threshold)))
        metrics["loss"] = float(loss_value)
        metrics["threshold"] = float(payload["extra"].get("best_threshold", self.best_threshold))

        with (self.run_dir / f"{split_name}_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        np.savez_compressed(
            self.run_dir / f"{split_name}_predictions.npz",
            y_true=targets,
            y_prob=probs,
        )
        self._plot_prediction_histogram(probs, targets, split_name=split_name)
        return metrics

    def _plot_history(self, history_df: pd.DataFrame) -> None:
        if history_df.empty:
            return
        plt.figure(figsize=(7, 4.5))
        plt.plot(history_df["epoch"], history_df["train_loss"], marker="o", label="train_loss")
        plt.plot(history_df["epoch"], history_df["val_loss"], marker="o", label="val_loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training history")
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.run_dir / "history_loss.png", dpi=200)
        plt.close()

        if "tuned_auprc" in history_df.columns:
            plt.figure(figsize=(7, 4.5))
            plt.plot(history_df["epoch"], history_df["tuned_auprc"], marker="o", label="val AUPRC")
            if "tuned_auroc" in history_df.columns:
                plt.plot(history_df["epoch"], history_df["tuned_auroc"], marker="o", label="val AUROC")
            plt.xlabel("Epoch")
            plt.ylabel("Score")
            plt.title("Validation ranking metrics")
            plt.legend()
            plt.tight_layout()
            plt.savefig(self.run_dir / "history_metrics.png", dpi=200)
            plt.close()

    def _plot_prediction_histogram(self, probs: np.ndarray, targets: np.ndarray, split_name: str) -> None:
        plt.figure(figsize=(7, 4.5))
        plt.hist(probs[targets == 0], bins=20, alpha=0.7, label="negative")
        plt.hist(probs[targets == 1], bins=20, alpha=0.7, label="positive")
        plt.xlabel("Predicted probability")
        plt.ylabel("Count")
        plt.title(f"{split_name} prediction histogram")
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.run_dir / f"{split_name}_prediction_hist.png", dpi=200)
        plt.close()
