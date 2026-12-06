import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita um arquivo CSV.")
    parser.add_argument("csv_path", type=Path, metavar="CSV")
    args = parser.parse_args()

    try:
        with args.csv_path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source, strict=True)
            columns = reader.fieldnames
            if not columns:
                parser.error("o CSV está vazio ou sem cabeçalho")

            row_count = sum(1 for _ in reader)
    except (OSError, UnicodeError, csv.Error) as error:
        parser.error(f"não foi possível ler {args.csv_path}: {error}")

    print(f"Registros: {row_count}")
    print(f"Colunas ({len(columns)}): {', '.join(columns)}")