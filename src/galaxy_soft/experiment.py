import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import csv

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
    parser.add_argument("--predictions-dir", type=Path)
    parser.add_argument("--checkpoints-dir", type=Path)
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
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    train_eval_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False)

    smoothing = 2.0 * sum(
        min(fraction, 1.0 - fraction) for _, fraction in train_data.samples
    ) / len(train_data)
    print(f"Label smoothing pareado: {smoothing:.4f}")

    validation_logits: dict[str, list[float]] = {}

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

        logits = [] if args.predictions_dir is not None else None
        f1, confusion = evaluate(model, val_loader, logits_out=logits)
        if logits is not None:
            validation_logits[regime] = logits
        print(f"{regime} | F1-macro de validação: {f1:.4f}")
        print(f"{regime} | matriz de confusão: {confusion.tolist()}")

        if args.checkpoints_dir is not None:
            args.checkpoints_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = args.checkpoints_dir / f"{regime}_seed_{args.seed}.pt"
            partial = checkpoint.with_suffix(".pt.partial")
            torch.save(model.state_dict(), partial)
            partial.replace(checkpoint)
            print(f"Checkpoint: {checkpoint}")


    if args.predictions_dir is not None:
        args.predictions_dir.mkdir(parents=True, exist_ok=True)
        destination = args.predictions_dir / f"val_seed_{args.seed}.csv"
        partial = destination.with_suffix(".csv.partial")

        with (
            (args.data_dir / "val.csv").open(encoding="utf-8", newline="") as source,
            partial.open("w", encoding="utf-8", newline="") as output,
        ):
            reader = csv.DictReader(source)
            writer = csv.writer(output)
            writer.writerow([
                "id_str", "spiral_vote_fraction", "total_votes", "reference_class",
                "soft_logit", "soft_class",
                "hard_logit", "hard_class",
                "smooth_logit", "smooth_class",
            ])

            for row, soft, hard, smooth in zip(
                reader,
                validation_logits["soft"],
                validation_logits["hard"],
                validation_logits["smooth"],
                strict=True,
            ):
                fraction = row["spiral_vote_fraction"]
                writer.writerow([
                    row["id_str"], fraction, row["total_votes"], int(float(fraction) >= 0.5),
                    soft, int(soft >= 0),
                    hard, int(hard >= 0),
                    smooth, int(smooth >= 0),
                ])

        partial.replace(destination)
        print(f"Previsões de validação: {destination}")
if __name__ == "__main__":
    main()