import argparse
import csv
from pathlib import Path
from galaxy_soft.labels import export_spiral_labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita um arquivo CSV.")
    parser.add_argument("csv_path", type=Path, metavar="CSV")
    parser.add_argument(
        "--spiral-labels",
        action="store_true",
        help="Exporta em CSV a fração de votos por braços espirais.",
    )
    args = parser.parse_args()

    try:
        if args.spiral_labels:
            export_spiral_labels(args.csv_path)
            return
        with args.csv_path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source, strict=True)
            columns = reader.fieldnames
            if not columns:
                parser.error("o CSV está vazio ou sem cabeçalho")

            row_count = sum(1 for _ in reader)
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        parser.error(f"não foi possível ler {args.csv_path}: {error}")

    print(f"Registros: {row_count}")
    print(f"Colunas ({len(columns)}): {', '.join(columns)}")