"""A small ResNet18 + DistilBERT/fallback vision-language-action policy."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class SimpleTextEncoder(nn.Module):
    """Learned byte embedding used when DistilBERT is unavailable."""

    output_dim = 128

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(257, self.output_dim, padding_idx=0)
        self.projection = nn.Sequential(nn.Linear(self.output_dim, self.output_dim), nn.ReLU())

    @staticmethod
    def tokenize(texts: Sequence[str], max_length: int = 64) -> torch.Tensor:
        rows = []
        for text in texts:
            encoded = list(text.encode("utf-8")[:max_length])
            rows.append(encoded + [0] * (max_length - len(encoded)))
        return torch.tensor(rows, dtype=torch.long)

    def forward(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        tokens = self.tokenize(texts).to(device)
        embedded = self.embedding(tokens)
        mask = tokens.ne(0).unsqueeze(-1)
        pooled = (embedded * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.projection(pooled)


class DistilBERTTextEncoder(nn.Module):
    """Frozen DistilBERT text encoder; weights must be local unless downloads are enabled."""

    def __init__(self, model_name: str, cache_dir: str, allow_download: bool) -> None:
        super().__init__()
        from transformers import AutoTokenizer, DistilBertModel

        kwargs = {"cache_dir": cache_dir, "local_files_only": not allow_download}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        self.model = DistilBertModel.from_pretrained(model_name, **kwargs)
        self.model.requires_grad_(False)
        self.model.eval()
        self.output_dim = int(self.model.config.dim)

    def train(self, mode: bool = True) -> "DistilBERTTextEncoder":
        super().train(mode)
        self.model.eval()
        return self

    def forward(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        tokens = self.tokenizer(list(texts), padding=True, truncation=True, return_tensors="pt")
        tokens = {key: value.to(device) for key, value in tokens.items()}
        with torch.no_grad():
            return self.model(**tokens).last_hidden_state[:, 0]


class TinyVLA(nn.Module):
    """Predict a fixed-length action chunk from image, language, and robot state."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        action_horizon: int = 1,
        use_image: bool = True,
        vision_pretrained: bool = False,
        freeze_vision: bool = False,
        language_backend: str = "auto",
        distilbert_model_name: str = "distilbert-base-uncased",
        cache_dir: str = "/mnt/mydata/gjy/cache",
        allow_model_download: bool = False,
        **legacy_kwargs: Any,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.use_image = bool(use_image)

        if self.use_image:
            weights = ResNet18_Weights.DEFAULT if vision_pretrained else None
            self.vision = resnet18(weights=weights)
            self.vision.fc = nn.Identity()
            if freeze_vision:
                self.vision.requires_grad_(False)
            vision_dim = 512
        else:
            self.vision = None
            vision_dim = 0

        self.language_backend = "simple"
        if language_backend in ("auto", "distilbert"):
            try:
                self.text = DistilBERTTextEncoder(
                    distilbert_model_name, cache_dir, allow_model_download
                )
                self.language_backend = "distilbert"
                print(f"Language encoder: DistilBERT ({distilbert_model_name})")
            except Exception as exc:
                print(
                    "DistilBERT unavailable; using simple text embedding "
                    f"({type(exc).__name__}: {exc})."
                )
                self.text = SimpleTextEncoder()
        else:
            self.text = SimpleTextEncoder()
            print("Language encoder: simple byte embedding")

        state_feature_dim = 128 if self.state_dim else 0
        self.state_encoder = (
            nn.Sequential(
                nn.Linear(self.state_dim, 128), nn.ReLU(),
                nn.Linear(128, 128), nn.ReLU(),
            )
            if self.state_dim else None
        )
        fused_dim = vision_dim + int(self.text.output_dim) + state_feature_dim
        self.policy = nn.Sequential(
            nn.Linear(fused_dim, 512), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, self.action_horizon * self.action_dim),
        )

    def train(self, mode: bool = True) -> "TinyVLA":
        super().train(mode)
        if self.vision is not None and not any(parameter.requires_grad for parameter in self.vision.parameters()):
            self.vision.eval()
        return self

    def forward(
        self, image: torch.Tensor, state: torch.Tensor, instructions: Sequence[str]
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        features = []
        if self.vision is not None:
            features.append(self.vision(image))
        features.append(self.text(instructions, device))
        if self.state_encoder is not None:
            features.append(self.state_encoder(state))
        fused = torch.cat(features, dim=-1)
        return self.policy(fused).view(-1, self.action_horizon, self.action_dim)


def weighted_action_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    action_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0),
) -> torch.Tensor:
    """Padding-aware action MSE with extra emphasis on the gripper dimension."""
    if prediction.shape != target.shape:
        raise ValueError(f"Prediction/target shape mismatch: {prediction.shape} vs {target.shape}")
    weights = torch.as_tensor(action_weights, device=prediction.device, dtype=prediction.dtype)
    if weights.numel() != prediction.shape[-1]:
        raise ValueError(
            f"Expected {prediction.shape[-1]} action weights, got {weights.numel()}"
        )
    if torch.any(weights <= 0):
        raise ValueError(f"Action weights must be positive, got {weights.tolist()}")
    per_step = ((prediction - target).pow(2) * weights).sum(dim=-1) / weights.sum()
    return (per_step * mask).sum() / mask.sum().clamp_min(1.0)


def model_kwargs_from_config(config: Dict[str, Any], info: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "state_dim": int(info["state_dim"]),
        "action_dim": int(info["action_dim"]),
        "action_horizon": int(config.get("action_horizon", 1)),
        "use_image": info.get("image_key") is not None,
        "vision_pretrained": bool(config.get("vision_pretrained", False)),
        "freeze_vision": bool(config.get("freeze_vision", False)),
        "language_backend": config.get("language_backend", "auto"),
        "distilbert_model_name": config.get("distilbert_model_name", "distilbert-base-uncased"),
        "cache_dir": config.get("cache_dir", "/mnt/mydata/gjy/cache"),
        "allow_model_download": bool(config.get("allow_model_download", False)),
    }
