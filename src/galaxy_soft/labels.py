import csv
import sys
from pathlib import Path

YES = "has-spiral-arms-gz2_yes"
NO = "has-spiral-arms-gz2_no"
TOTAL = "has-spiral-arms-gz2_total-votes"
REQUIRED_COLUMNS = {"id_str", YES, NO, TOTAL}


def export_spiral_labels(csv_path: Path) -> None:
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"colunas ausentes: {', '.join(sorted(missing))}")

        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["id_str", "spiral_vote_fraction", "total_votes"])

        skipped = 0
        for row in reader:
            try:
                yes = int(row[YES])
                no = int(row[NO])
                total = int(row[TOTAL])
            except (TypeError, ValueError) as error:
                raise ValueError(f"contagem inválida na linha {reader.line_num}") from error

            if min(yes, no, total) < 0 or yes + no != total:
                raise ValueError(f"votos inconsistentes na linha {reader.line_num}")

            if total == 0:
                skipped += 1
                continue

            writer.writerow([row["id_str"], yes / total, total])

    print(f"Galáxias sem votos ignoradas: {skipped}", file=sys.stderr)