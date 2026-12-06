import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    *,
    logits_out: list[float] | None = None,
) -> tuple[float, torch.Tensor]:
    model.eval()
    confusion = torch.zeros((2, 2), dtype=torch.int64)

    device = next(model.parameters()).device

    for images, fractions in loader:
        images = images.to(device)
        fractions = fractions.to(device)
        targets = (fractions >= 0.5).long()
        logits = model(images)
        predictions = (logits >= 0).long()
        if logits_out is not None:
            logits_out.extend(logits.cpu().tolist())
        counts = torch.bincount(2 * targets + predictions, minlength=4)
        confusion += counts.reshape(2, 2).cpu()

    if confusion.sum().item() == 0:
        raise ValueError("O conjunto de validação está vazio.")

    true_positives = confusion.diag()
    denominators = confusion.sum(dim=1) + confusion.sum(dim=0)
    f1_by_class = 2 * true_positives / denominators.clamp_min(1)

    return f1_by_class.mean().item(), confusion