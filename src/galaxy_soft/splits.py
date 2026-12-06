import argparse
import csv
import random
from pathlib import Path

from galaxy_soft.labels import NO, TOTAL, YES

COLUMNS = ["id_str", "spiral_vote_fraction", "total_votes"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Cria partições estratificadas do GZ2.")
    parser.add_argument("votes_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    groups: dict[int, list[tuple[str, float, int]]] = {0: [], 1: []}

    with args.votes_csv.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            yes, no, total = int(row[YES]), int(row[NO]), int(row[TOTAL])
            if total >= 5 and yes != no:
                groups[int(yes > no)].append((row["id_str"], yes / total, total))

    rng = random.Random(42)
    train, val = [], []

    for label, group in groups.items():
        group.sort(key=lambda sample: sample[0])
        rng.shuffle(group)
        val_size = round(len(group) * 0.10)
        val.extend(group[:val_size])
        train.extend(group[val_size:])
        print(f"Classe {label} | treino: {len(group) - val_size} | validação: {val_size}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for name, rows in (("train", train), ("val", val)):
        rng.shuffle(rows)
        with (args.output_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        print(f"{name}: {len(rows)} galáxias")


if __name__ == "__main__":
    main()