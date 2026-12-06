import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    *,
    hard_labels: bool,
    smoothing: float = 0.0,
) -> float:
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    loss_sum = 0.0
    sample_count = 0

    device = next(model.parameters()).device

    for images, fractions in loader:
        images = images.to(device)
        fractions = fractions.to(device)
        targets = fractions
        if hard_labels:
            targets = (fractions >= 0.5).to(fractions.dtype)
            targets = targets * (1.0 - smoothing) + 0.5 * smoothing

        optimizer.zero_grad()
        loss = loss_fn(model(images), targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.numel()
        loss_sum += loss.item() * batch_size
        sample_count += batch_size

    if sample_count == 0:
        raise ValueError("O carregador não forneceu amostras.")

    return loss_sum / sample_count