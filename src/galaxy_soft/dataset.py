import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


class GalaxySpiralDataset(Dataset):
    def __init__(
        self,
        labels_path: Path,
        image_dir: Path,
        image_size: int = 128,
    ) -> None:
        self.image_size = image_size

        with labels_path.open(encoding="utf-8", newline="") as source:
            self.samples = [
                (image_dir / row["id_str"], float(row["spiral_vote_fraction"]))
                for row in csv.DictReader(source)
            ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, probability = self.samples[index]

        with Image.open(image_path) as source:
            image = source.convert("RGB").resize(
                (self.image_size, self.image_size),
                Image.Resampling.BILINEAR,
            )

        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        pixels = pixels.reshape(self.image_size, self.image_size, 3)
        pixels = pixels.permute(2, 0, 1).float().div(255)
        label = torch.tensor(probability, dtype=torch.float32)

        return pixels, label