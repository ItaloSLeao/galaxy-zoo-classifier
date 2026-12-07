"""Read and validate the official Galaxy Zoo 2 test study for the demo."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

SEEDS = tuple(range(42, 47))
REGIMES = ("soft", "hard", "smooth")
WEB_ROOT = Path(__file__).resolve().parents[2] / "demo" / "galaxy-zoo"
RESULTS_REFERENCE = "f9326da1e7a0ac87040e68b6318ef86c6874f3cf59283907a6be761065278f63"


def read_study(results_zip: Path, assets_dir: Path) -> dict:
    results = {}
    reference = None
    digest = hashlib.sha256()
    with ZipFile(results_zip) as archive:
        for seed in SEEDS:
            payload = archive.read(f"test_seed_{seed}.csv")
            digest.update(payload)
            rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
            metadata = {
                row["id_str"]: (
                    float(row["spiral_vote_fraction"]),
                    int(row["total_votes"]),
                    int(row["reference_class"]),
                )
                for row in rows
            }
            if len(metadata) != len(rows) or not rows:
                raise ValueError(f"O resultado da semente {seed} está vazio ou tem IDs repetidos.")
            if reference is None:
                reference = metadata
            if metadata != reference:
                raise ValueError(f"Os IDs ou rótulos da semente {seed} diferem das anteriores.")

            matrices = {regime: [[0, 0], [0, 0]] for regime in REGIMES}
            for row in rows:
                fraction, votes, target = metadata[row["id_str"]]
                if not 0 <= fraction <= 1 or fraction == 0.5 or votes < 5 or target != int(fraction > 0.5):
                    raise ValueError(f"Rótulo de teste inconsistente: {row['id_str']}")
                for regime in REGIMES:
                    logit = float(row[f"{regime}_logit"])
                    predicted = int(row[f"{regime}_class"])
                    if not math.isfinite(logit) or predicted != int(logit >= 0):
                        raise ValueError(f"Previsão inválida: {seed}, {regime}, {row['id_str']}")
                    matrices[regime][target][predicted] += 1

            results[seed] = {}
            for regime, matrix in matrices.items():
                (tn, fp), (fn, tp) = matrix
                if not (tn + fp and fn + tp):
                    raise ValueError("O teste precisa conter as duas classes.")
                results[seed][regime] = {
                    "matrix": matrix,
                    "f1": (2 * tn / (2 * tn + fp + fn) + 2 * tp / (2 * tp + fp + fn)) / 2,
                    "pos": tp / (tp + fn),
                    "neg": tn / (tn + fp),
                }

    samples = json.loads((assets_dir / "examples.json").read_text(encoding="utf-8"))
    examples = []
    for sample in samples:
        galaxy_id = sample["id"]
        if galaxy_id in reference:
            fraction, votes, _ = reference[galaxy_id]
            examples.append(
                {**sample, "image": f"assets/{galaxy_id}", "fraction": fraction, "votes": votes}
            )

    return {
        "count": len(reference),
        "results": results,
        "means": {
            regime: mean(result[regime]["f1"] for result in results.values())
            for regime in REGIMES
        },
        "samples": examples,
        "ci": [0.00619504, 0.01082015] if digest.hexdigest() == RESULTS_REFERENCE else None,
    }
