"""Training and inference. The only module that touches the GPU."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .config import Train
from .model import SmallResNet


def pick_device(preference: str = "auto") -> torch.device:
    if preference not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("device must be auto, cpu, cuda, or mps")
    if preference == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available; use --device cpu or --device auto")
    if preference == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available; use --device cpu or --device auto")
    if preference != "auto":
        return torch.device(preference)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _prepare(x_uint8: torch.Tensor) -> torch.Tensor:
    return (x_uint8.float() / 255.0 - 0.5) / 0.25


def _augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random horizontal and vertical flips, decided per image."""
    n = x.shape[0]
    h = torch.rand(n, generator=gen) < 0.5
    v = torch.rand(n, generator=gen) < 0.5
    x = torch.where(h.to(x.device)[:, None, None, None], x.flip(3), x)
    return torch.where(v.to(x.device)[:, None, None, None], x.flip(2), x)


def train_model(
    x: np.ndarray, y: np.ndarray, num_classes: int, cfg: Train, seed: int, device: torch.device
) -> SmallResNet:
    """Train a fresh model on the labelled images.

    There is no validation set and no early stopping: with 100 labels you cannot afford to
    hold any back, so every strategy gets the same fixed step budget instead.
    """
    if x.shape[0] < 2:
        raise ValueError("need at least 2 labelled images to train (batch norm)")
    if cfg.batch_size < 2:
        raise ValueError("train.batch_size must be at least 2")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = SmallResNet(num_classes).to(device)
    x_all = torch.from_numpy(x).to(device)
    y_all = torch.from_numpy(y).long().to(device)
    n = x_all.shape[0]
    batch = min(cfg.batch_size, n)
    steps_per_epoch = math.ceil(n / batch) - int(n % batch == 1)
    total_steps = max(cfg.min_steps, cfg.epochs * steps_per_epoch)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=total_steps)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    step = 0
    while step < total_steps:
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            if idx.shape[0] < 2:  # batch norm cannot train on a single image
                continue
            idx = idx.to(device)
            xb = _augment(_prepare(x_all[idx]), gen)
            loss = loss_fn(model(xb), y_all[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step >= total_steps:
                break
    return model


@torch.no_grad()
def predict(
    model: SmallResNet, x: np.ndarray, device: torch.device, batch_size: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities and embeddings for a set of images."""
    model.eval()
    probs: list[np.ndarray] = []
    embs: list[np.ndarray] = []
    for start in range(0, x.shape[0], batch_size):
        xb = _prepare(torch.from_numpy(x[start : start + batch_size]).to(device))
        feats = model.features(xb)
        probs.append(torch.softmax(model.head(feats), dim=1).cpu().numpy())
        embs.append(feats.cpu().numpy())
    if not probs:
        return np.zeros((0, model.head.out_features), np.float32), np.zeros(
            (0, model.embedding_dim), np.float32
        )
    return np.concatenate(probs), np.concatenate(embs)
