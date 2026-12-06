import argparse
import csv
import hashlib
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REVISION = "7d1040db6ae5da099c710e3a6114349d846481d4"


def save_image(destination: Path, payload: bytes) -> None:
    partial = destination.with_suffix(".part")
    partial.write_bytes(payload)
    partial.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara um subconjunto fixo do GZ2.")
    parser.add_argument("base_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--reuse-images", type=Path)
    args = parser.parse_args()

    split_dir = args.base_dir / "gz2_split_v1"
    splits = {}

    for name, size in (("train", 4096), ("val", 1024)):
        with (split_dir / f"{name}.csv").open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            rows = list(islice(reader, size))

        if len(rows) != size:
            parser.error(f"{name}: esperava {size} galáxias, encontrei {len(rows)}")
        splits[name] = (reader.fieldnames, rows)

    ids = [row["id_str"] for _, rows in splits.values() for row in rows]
    if len(set(ids)) != len(ids):
        parser.error("a seleção contém IDs repetidos")
    if any(Path(galaxy_id).name != galaxy_id or not galaxy_id.endswith(".jpg") for galaxy_id in ids):
        parser.error("a seleção contém um nome de imagem inválido")

    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    pending = {galaxy_id for galaxy_id in ids if not (image_dir / galaxy_id).is_file()}

    if args.reuse_images is not None:
        reused = 0
        for galaxy_id in sorted(pending):
            source = args.reuse_images / galaxy_id
            if source.is_file():
                save_image(image_dir / galaxy_id, source.read_bytes())
                pending.remove(galaxy_id)
                reused += 1
        print(f"Imagens reaproveitadas: {reused}", flush=True)

    for index in range(5):
        if not pending:
            break

        shard = f"data/train-{index:05d}-of-00005.parquet"
        print(f"Parquet {index + 1}/5 | {len(pending)} imagens restantes", flush=True)
        local_path = hf_hub_download(
            repo_id="mwalmsley/gz2",
            repo_type="dataset",
            revision=REVISION,
            filename=shard,
            cache_dir=args.base_dir / "hf-cache",
            token=False,
        )

        with pq.ParquetFile(local_path) as parquet:
            for batch in parquet.iter_batches(batch_size=256, columns=["id_str", "image"]):
                identifiers, images = batch.column(0), batch.column(1)
                for position, galaxy_id in enumerate(identifiers.to_pylist()):
                    if galaxy_id not in pending:
                        continue

                    payload = (images[position].as_py() or {}).get("bytes")
                    if not payload:
                        raise SystemExit(f"Imagem sem bytes no Parquet: {galaxy_id}")

                    save_image(image_dir / galaxy_id, payload)
                    pending.remove(galaxy_id)

    if pending:
        raise SystemExit(f"Faltaram {len(pending)} imagens. Exemplo: {min(pending)}")

    for name, (columns, rows) in splits.items():
        path = args.output_dir / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

        positives = sum(float(row["spiral_vote_fraction"]) > 0.5 for row in rows)
        print(f"{name}: {len(rows)} | classe 0: {len(rows) - positives} | classe 1: {positives}")
        print(f"SHA-256 {path.name}: {hashlib.sha256(path.read_bytes()).hexdigest()}")

    print(f"Imagens prontas: {len(ids)}")


if __name__ == "__main__":
    main()