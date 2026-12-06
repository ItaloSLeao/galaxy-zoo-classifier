import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from galaxy_soft.dataset import GalaxySpiralDataset
from galaxy_soft.evaluation import evaluate
from galaxy_soft.model import SpiralCNN
from galaxy_soft.training import train_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara rótulos suaves e duros.")
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA indisponível neste ambiente")

    if args.epochs < 1:
        parser.error("--epochs deve ser pelo menos 1")

    if args.batch_size < 1:
        parser.error("--batch-size deve ser pelo menos 1")


    image_dir = args.data_dir / "images"
    train_data = GalaxySpiralDataset(args.data_dir / "train.csv", image_dir)
    val_data = GalaxySpiralDataset(args.data_dir / "val.csv", image_dir)

    train_ids = {path.name for path, _ in train_data.samples}
    val_ids = {path.name for path, _ in val_data.samples}
    if not train_ids or not val_ids:
        parser.error("treino e validação precisam ter pelo menos uma imagem")
    if len(train_ids) != len(train_data) or len(val_ids) != len(val_data):
        parser.error("há identificadores repetidos dentro de um conjunto")
    if train_ids & val_ids:
        parser.error("há imagens em comum entre treino e validação")

    torch.manual_seed(args.seed)
    initial_model = SpiralCNN()
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
    train_eval_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False)

    smoothing = 2.0 * sum(
        min(fraction, 1.0 - fraction) for _, fraction in train_data.samples
    ) / len(train_data)
    print(f"Label smoothing pareado: {smoothing:.4f}")

    for regime in ("soft", "hard", "smooth"):
        train_loader = DataLoader(
            train_data,
            batch_size=args.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
        model = deepcopy(initial_model).to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(
                model,
                train_loader,
                optimizer,
                hard_labels=regime in {"hard", "smooth"},
                smoothing=smoothing if regime == "smooth" else 0.0,
            )
            print(f"{regime} | época {epoch} | loss={loss:.4f}")

        train_f1, train_confusion = evaluate(model, train_eval_loader)
        print(f"{regime} | F1-macro de treino: {train_f1:.4f}")
        print(f"{regime} | matriz de treino: {train_confusion.tolist()}")

        f1, confusion = evaluate(model, val_loader)
        print(f"{regime} | F1-macro de validação: {f1:.4f}")
        print(f"{regime} | matriz de confusão: {confusion.tolist()}")


if __name__ == "__main__":
    main()