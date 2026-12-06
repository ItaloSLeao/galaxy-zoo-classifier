import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from galaxy_soft.dataset import GalaxySpiralDataset
from galaxy_soft.evaluation import evaluate
from galaxy_soft.model import SpiralCNN


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia pesos salvos da SpiralCNN.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("labels_csv", type=Path)
    parser.add_argument("image_dir", type=Path)
    args = parser.parse_args()

    model = SpiralCNN()
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)

    dataset = GalaxySpiralDataset(args.labels_csv, args.image_dir)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    f1_macro, confusion = evaluate(model, loader)

    print(f"F1-macro: {f1_macro:.4f}")
    print(f"Matriz de confusão: {confusion.tolist()}")


if __name__ == "__main__":
    main()