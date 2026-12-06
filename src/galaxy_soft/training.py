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
) -> float:
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    loss_sum = 0.0
    sample_count = 0

    for images, fractions in loader:
        targets = (fractions >= 0.5).to(fractions.dtype) if hard_labels else fractions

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