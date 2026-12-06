import argparse
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader

from galaxy_soft.dataset import GalaxySpiralDataset
from galaxy_soft.labels import NO, TOTAL, YES
from galaxy_soft.model import SpiralCNN
from galaxy_soft.prepare_subset import REVISION, save_image

SEEDS = range(42, 47)
REGIMES = ("soft", "hard", "smooth")
TRAIN_COMMIT = "c6d1355207ebeebcf7ee119dc7da0a9600d3ff88"


def load_models(bundle_dir: Path) -> list[SpiralCNN]:
    models = []
    for seed in SEEDS:
        with ZipFile(bundle_dir / f"gz2_treino_final_seed_{seed}.zip") as bundle:
            commit = bundle.read("code_commit.txt").decode().strip()
            if commit != TRAIN_COMMIT:
                raise ValueError(f"Semente {seed}: commit inesperado: {commit}")

            for regime in REGIMES:
                payload = bundle.read(f"{regime}_seed_{seed}.pt")
                weights = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                model = SpiralCNN()
                model.load_state_dict(weights)
                models.append(model.eval())

    return models


def prepare_test(base_dir: Path, output_dir: Path) -> Path:
    with (base_dir / "gz2_train_votes.csv").open(encoding="utf-8", newline="") as source:
        train_ids = {row["id_str"] for row in csv.DictReader(source)}

    parquet_path = hf_hub_download(
        repo_id="mwalmsley/gz2",
        repo_type="dataset",
        revision=REVISION,
        filename="data/test-00000-of-00001.parquet",
        cache_dir=base_dir / "hf-cache",
        token=False,
    )
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    eligible = []

    with pq.ParquetFile(parquet_path) as parquet:
        columns = ["id_str", YES, NO, TOTAL, "image"]
        for batch in parquet.iter_batches(batch_size=256, columns=columns):
            for row in batch.to_pylist():
                galaxy_id = row["id_str"]
                if galaxy_id in train_ids or galaxy_id in seen:
                    raise ValueError(f"ID sobreposto ou repetido: {galaxy_id}")
                if Path(galaxy_id).name != galaxy_id or not galaxy_id.endswith(".jpg"):
                    raise ValueError(f"Nome de imagem inválido: {galaxy_id}")
                seen.add(galaxy_id)

                yes, no, total = row[YES], row[NO], row[TOTAL]
                if None in (yes, no, total) or min(yes, no, total) < 0 or yes + no != total:
                    raise ValueError(f"Votos inconsistentes: {galaxy_id}")
                if total < 5 or yes == no:
                    continue

                payload = (row["image"] or {}).get("bytes")
                if not payload:
                    raise ValueError(f"Imagem ausente: {galaxy_id}")

                destination = image_dir / galaxy_id
                if not destination.is_file():
                    save_image(destination, payload)
                eligible.append((galaxy_id, yes / total, total))

    if not eligible:
        raise ValueError("Nenhuma galáxia elegível no teste.")

    labels_path = output_dir / "test.csv"
    with labels_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["id_str", "spiral_vote_fraction", "total_votes"])
        writer.writerows(eligible)

    positives = sum(fraction > 0.5 for _, fraction, _ in eligible)
    print(f"Teste: {len(seen)} registros | {len(eligible)} elegíveis", flush=True)
    print(f"Classe 0: {len(eligible) - positives} | classe 1: {positives}", flush=True)
    print(f"SHA-256 test.csv: {hashlib.sha256(labels_path.read_bytes()).hexdigest()}")
    return labels_path


@torch.inference_mode()
def evaluate_all(models: list[SpiralCNN], labels_path: Path) -> None:
    folder = labels_path.parent
    dataset = GalaxySpiralDataset(labels_path, folder / "images")
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    batches = []
    for step, (images, _) in enumerate(loader, start=1):
        batches.append(torch.stack([model(images) for model in models], dim=1))
        if step % 25 == 0 or step == len(loader):
            print(f"Lotes avaliados: {step}/{len(loader)}", flush=True)

    scores = torch.cat(batches).reshape(len(dataset), len(SEEDS), len(REGIMES))
    if not torch.isfinite(scores).all().item():
        raise ValueError("A avaliação produziu logits não finitos.")

    with labels_path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    archive_path = folder / "gz2_resultados_teste_42_46.zip"
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for index, seed in enumerate(SEEDS):
            buffer = io.StringIO(newline="")
            writer = csv.writer(buffer)
            columns = ["id_str", "spiral_vote_fraction", "total_votes", "reference_class"]
            for regime in REGIMES:
                columns.extend([f"{regime}_logit", f"{regime}_class"])
            writer.writerow(columns)

            for row, logits in zip(rows, scores[:, index, :].tolist(), strict=True):
                fraction = row["spiral_vote_fraction"]
                values = [
                    row["id_str"], fraction, row["total_votes"],
                    int(float(fraction) > 0.5),
                ]
                for logit in logits:
                    values.extend([logit, int(logit >= 0)])
                writer.writerow(values)

            archive.writestr(f"test_seed_{seed}.csv", buffer.getvalue())

    print(f"Resultado: {archive_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia os 15 modelos no teste oficial do GZ2.")
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("bundle_dir", type=Path)
    args = parser.parse_args()

    models = load_models(args.bundle_dir)
    print(f"Checkpoints carregados: {len(models)}", flush=True)
    labels_path = prepare_test(args.data_dir, args.data_dir / "gz2_test_final")
    evaluate_all(models, labels_path)


if __name__ == "__main__":
    main()