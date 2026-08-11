#!/usr/bin/env python3
"""Train a minimal vision-language-action behavior-cloning policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from models.tiny_vla import TinyVLA, weighted_action_mse, model_kwargs_from_config
from vla_core import ActionNormalizer, RobomimicVLADataset, configure_cache, seed_everything


PROJECT_DIR = Path(__file__).resolve().parent


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    required = ["dataset_path", "batch_size", "epochs", "lr", "checkpoint_dir"]
    missing = [key for key in required if key not in config]
    if missing:
        raise KeyError(f"Missing required config keys: {missing}")
    return config


def make_loaders(
    train_dataset: RobomimicVLADataset,
    val_dataset: RobomimicVLADataset,
    config: Dict[str, Any],
    max_samples: Optional[int],
):
    seed = int(config.get("seed", 42))
    if len(train_dataset) != len(val_dataset) or train_dataset.samples != val_dataset.samples:
        raise ValueError("Train and validation dataset indices do not match")
    indices = torch.randperm(
        len(train_dataset), generator=torch.Generator().manual_seed(seed)
    ).tolist()
    if max_samples is not None:
        indices = indices[:max_samples]
    if len(indices) < 2:
        raise ValueError("At least two samples are required for train/validation split")
    val_count = max(1, int(len(indices) * float(config.get("val_fraction", 0.1))))
    val_count = min(val_count, len(indices) - 1)
    val_indices, train_indices = indices[:val_count], indices[val_count:]
    kwargs = {
        "batch_size": int(config["batch_size"]),
        "num_workers": int(config.get("num_workers", 0)),
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(Subset(train_dataset, train_indices), shuffle=True, **kwargs)
    val_loader = DataLoader(Subset(val_dataset, val_indices), shuffle=False, **kwargs)
    print(f"Split: train={len(train_indices)}, validation={len(val_indices)}")
    return train_loader, val_loader


def run_epoch(
    model,
    loader,
    device,
    normalizer: ActionNormalizer,
    action_weights,
    optimizer=None,
    max_steps=None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss, batches = 0.0, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            image = batch["image"].to(device)
            state = batch["state"].to(device)
            actions = batch["actions"].to(device)
            normalized_actions = normalizer.normalize(actions)
            mask = batch["action_mask"].to(device)
            prediction = model(image, state, batch["instruction"])
            loss = weighted_action_mse(
                prediction, normalized_actions, mask, action_weights=action_weights
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
            if max_steps is not None and batches >= max_steps:
                break
    return total_loss / max(batches, 1)


def save_checkpoint(
    path: Path,
    model: TinyVLA,
    optimizer,
    epoch: int,
    val_loss: float,
    config,
    model_kwargs,
    normalizer: ActionNormalizer,
    action_weights,
):
    payload = {
        "epoch": epoch,
        "val_loss": val_loss,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
        "model_kwargs": model_kwargs,
        "language_backend": model.language_backend,
        "action_stats": normalizer.to_dict(),
        "action_weights": list(action_weights),
    }
    torch.save(payload, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_DIR / "config.yaml"))
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    parser.add_argument("--max-steps", type=int, default=None, help="Limit batches per epoch for smoke tests")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit indexed samples for smoke tests")
    args = parser.parse_args()

    config = load_config(args.config)
    configure_cache(config.get("cache_dir", "/mnt/mydata/gjy/cache"))
    seed_everything(int(config.get("seed", 42)))
    checkpoint_dir = Path(config["checkpoint_dir"]).expanduser().resolve()
    logs_dir = Path(config.get("logs_dir", PROJECT_DIR / "logs")).expanduser().resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    dataset_kwargs = {
        "dataset_path": config["dataset_path"],
        "action_horizon": int(config.get("action_horizon", 1)),
        "image_size": int(config.get("image_size", 84)),
        "image_key": config.get("image_key", "auto"),
        "state_keys": config.get("state_keys", "auto"),
        "instruction": config.get("instruction", "pick up the box"),
        "brightness_range": config.get("brightness_range", [0.8, 1.2]),
        "crop_scale_min": float(config.get("crop_scale_min", 0.9)),
    }
    train_dataset = RobomimicVLADataset(
        **dataset_kwargs,
        augment_image=bool(config.get("image_augmentation", True)),
        print_info=True,
    )
    val_dataset = RobomimicVLADataset(
        **dataset_kwargs,
        augment_image=False,
        print_info=False,
    )
    print(f"dataset state_dim: {train_dataset.info['state_dim']}")
    print(f"dataset action_dim: {train_dataset.info['action_dim']}")
    if int(train_dataset.info["action_dim"]) != 7:
        raise ValueError(
            "Expected robomimic OSC action_dim=7 "
            f"([dx,dy,dz,dRx,dRy,dRz,gripper]), got {train_dataset.info['action_dim']}"
        )

    normalizer = ActionNormalizer.from_hdf5(
        config["dataset_path"], epsilon=float(config.get("action_normalizer_epsilon", 1e-6))
    )
    if normalizer.action_dim != int(train_dataset.info["action_dim"]):
        raise ValueError(
            f"Action stats dim={normalizer.action_dim} but dataset action_dim="
            f"{train_dataset.info['action_dim']}"
        )
    action_stats_path = checkpoint_dir / "action_stats.json"
    normalizer.save(action_stats_path)
    normalizer.print_summary()
    print(f"Action statistics saved to: {action_stats_path}")

    action_weights = config.get("action_loss_weights", [1, 1, 1, 1, 1, 1, 5])
    if len(action_weights) != normalizer.action_dim:
        raise ValueError(
            f"Expected {normalizer.action_dim} action loss weights, got {len(action_weights)}"
        )
    print(f"Action loss weights: {action_weights}")
    print(
        "Image augmentation: "
        f"enabled={train_dataset.augment_image}, brightness={train_dataset.brightness_range}, "
        f"crop_scale_min={train_dataset.crop_scale_min}"
    )

    train_loader, val_loader = make_loaders(
        train_dataset, val_dataset, config, args.max_samples
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_kwargs = model_kwargs_from_config(config, train_dataset.info)
    model = TinyVLA(**model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]))
    epochs = args.epochs if args.epochs is not None else int(config["epochs"])
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}; epochs: {epochs}")

    best_loss = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model, train_loader, device, normalizer, action_weights, optimizer, args.max_steps
        )
        val_loss = run_epoch(
            model, val_loader, device, normalizer, action_weights, max_steps=args.max_steps
        )
        history.append(
            {"epoch": epoch, "train_weighted_mse": train_loss, "val_weighted_mse": val_loss}
        )
        save_checkpoint(
            checkpoint_dir / "latest_model.pt", model, optimizer, epoch, val_loss,
            config, model_kwargs, normalizer, action_weights,
        )
        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(
                checkpoint_dir / "best_model.pt", model, optimizer, epoch, val_loss,
                config, model_kwargs, normalizer, action_weights,
            )
        print(
            f"Epoch {epoch:03d}/{epochs}: train_weighted_mse={train_loss:.6f} "
            f"val_weighted_mse={val_loss:.6f}"
        )
        with open(logs_dir / "training_history.json", "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
    print(f"Training complete. Best validation MSE: {best_loss:.6f}")
    print(f"Checkpoints: {checkpoint_dir}")


if __name__ == "__main__":
    main()
