#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from lensedsn.config import load_yaml, save_yaml
from lensedsn.data.dataset import PackedMultimodalDataset, fit_standardizer, multimodal_collate_fn, stratified_split_indices
from lensedsn.data.packaging import load_packed_dataset
from lensedsn.models.factory import build_model
from lensedsn.training.engine import Trainer
from lensedsn.training.losses import build_loss
from lensedsn.utils.reproducibility import set_seed, seed_worker


def build_scheduler(optimizer: torch.optim.Optimizer, train_cfg: dict):
    schedule = train_cfg.get("scheduler", "cosine")
    if schedule == "none":
        return None
    if schedule == "cosine":
        max_epochs = int(train_cfg.get("max_epochs", 30))
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    if schedule == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 20], gamma=0.1)
    raise ValueError(f"Unknown scheduler: {schedule}")


def make_sampler(y: np.ndarray) -> WeightedRandomSampler:
    class_counts = np.bincount(y.astype(int), minlength=2)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[y.astype(int)]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a modular multimodal lensed-SN classifier.")
    parser.add_argument("--data", type=str, required=True, help="Packed dataset NPZ path.")
    parser.add_argument("--model-config", type=str, required=True, help="Model YAML config.")
    parser.add_argument("--train-config", type=str, required=True, help="Training YAML config.")
    parser.add_argument("--outdir", type=str, required=True, help="Directory to store run outputs.")
    args = parser.parse_args()

    model_cfg = load_yaml(args.model_config)
    train_cfg = load_yaml(args.train_config)

    run_dir = Path(args.outdir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(model_cfg, run_dir / "model_config_snapshot.yaml")
    save_yaml(train_cfg, run_dir / "train_config_snapshot.yaml")

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    arrays, meta = load_packed_dataset(args.data)
    splits = stratified_split_indices(
        y=arrays["y"],
        train_fraction=float(train_cfg.get("train_fraction", 0.7)),
        val_fraction=float(train_cfg.get("val_fraction", 0.15)),
        seed=seed,
    )
    with (run_dir / "splits.json").open("w", encoding="utf-8") as f:
        json.dump({k: v.tolist() for k, v in splits.items()}, f, indent=2)

    standardizer = fit_standardizer(
        lightcurve=arrays["lightcurve"][splits["train"]],
        metadata=arrays["metadata"][splits["train"]],
        lightcurve_feature_names=meta["lightcurve_feature_names"],
        metadata_feature_names=meta["metadata_feature_names"],
    )

    train_ds = PackedMultimodalDataset(arrays, indices=splits["train"], standardizer=standardizer)
    val_ds = PackedMultimodalDataset(arrays, indices=splits["val"], standardizer=standardizer)
    test_ds = PackedMultimodalDataset(arrays, indices=splits["test"], standardizer=standardizer)

    balanced = bool(train_cfg.get("balanced_sampler", True))
    sampler = make_sampler(arrays["y"][splits["train"]]) if balanced else None

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg.get("batch_size", 32)),
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=multimodal_collate_fn,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(train_cfg.get("batch_size", 32)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=multimodal_collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(train_cfg.get("batch_size", 32)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=multimodal_collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_cfg, meta).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    criterion = build_loss(train_cfg, y_train=torch.tensor(arrays["y"][splits["train"]]))
    if hasattr(criterion, "to"):
        criterion = criterion.to(device)

    scheduler = build_scheduler(optimizer, train_cfg)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        run_dir=run_dir,
        scheduler=scheduler,
        max_epochs=int(train_cfg.get("max_epochs", 30)),
        grad_clip=float(train_cfg["grad_clip"]) if train_cfg.get("grad_clip", None) is not None else None,
        amp=bool(train_cfg.get("amp", True)),
        early_stopping_metric=str(train_cfg.get("early_stopping_metric", "auprc")),
        early_stopping_mode=str(train_cfg.get("early_stopping_mode", "max")),
        early_stopping_patience=int(train_cfg.get("early_stopping_patience", 10)),
        ema_decay=float(train_cfg["ema_decay"]) if train_cfg.get("ema_decay", None) is not None else None,
        threshold_metric=str(train_cfg.get("threshold_metric", "f1")),
    )

    history_df = trainer.fit(train_loader, val_loader)
    val_metrics = trainer.final_evaluate(val_loader, split_name="val")
    test_metrics = trainer.final_evaluate(test_loader, split_name="test")

    summary = {
        "run_dir": str(run_dir.resolve()),
        "device": str(device),
        "best_threshold": float(val_metrics["threshold"]),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history_rows": int(len(history_df)),
    }
    with (run_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
