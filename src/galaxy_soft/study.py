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
EVAL_TABLES_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "avaliacao" / "tabelas"
RESULTS_REFERENCE = "f9326da1e7a0ac87040e68b6318ef86c6874f3cf59283907a6be761065278f63"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def read_analysis(tables_dir: Path) -> dict | None:
    required = (
        "03_coortes.csv",
        "04_distribuicao_votacao.csv",
        "05_historico_loss_original.csv",
        "09_metricas_resumo_cinco_sementes.csv",
        "13_treino_val_teste.csv",
        "14_contrastes_bootstrap.csv",
        "18_calibracao_faixas.csv",
        "19_calibracao_ece.csv",
        "20_desempenho_por_estrato.csv",
        "21_erros_pareados_por_estrato.csv",
        "22_varredura_limiar_validacao.csv",
    )
    if not tables_dir.is_dir() or not all((tables_dir / name).is_file() for name in required):
        return None

    cohorts = {"treino": {"n": 4096}}
    for row in _read_csv(tables_dir / "03_coortes.csv"):
        cohorts[row["particao"]] = {
            "n": int(row["n"]),
            "neg": int(row["classe_0"]),
            "pos": int(row["classe_1"]),
            "medianVotes": int(float(row["votos_mediana"])),
            "q1Votes": int(float(row["votos_q1"])),
            "q3Votes": int(float(row["votos_q3"])),
        }

    voting = {"margem": [], "faixa_votos": []}
    vote_rows = [r for r in _read_csv(tables_dir / "04_distribuicao_votacao.csv") if r["particao"] == "teste"]
    for key, order in (
        ("margem", ("até 0,10", "0,10–0,25", "acima de 0,25")),
        ("faixa_votos", ("5–9", "10–19", "20 ou mais")),
    ):
        for label in order:
            subset = [r for r in vote_rows if r[key] == label]
            neg = sum(int(r["n"]) for r in subset if r["reference_class"] == "0")
            pos = sum(int(r["n"]) for r in subset if r["reference_class"] == "1")
            voting[key].append({"label": label, "neg": neg, "pos": pos, "total": neg + pos})

    loss_seeds: dict[str, dict[str, list[float]]] = {
        str(seed): {regime: [] for regime in REGIMES} for seed in SEEDS
    }
    for row in _read_csv(tables_dir / "05_historico_loss_original.csv"):
        loss_seeds[row["seed"]][row["regime"]].append(_round(float(row["loss_registrada"]), 4))
    epochs = list(range(1, len(loss_seeds[str(SEEDS[0])]["soft"]) + 1))
    loss_mean = {
        regime: [
            _round(mean(loss_seeds[str(seed)][regime][idx] for seed in SEEDS), 4)
            for idx in range(len(epochs))
        ]
        for regime in REGIMES
    }

    gen_rows = _read_csv(tables_dir / "13_treino_val_teste.csv")
    generalization = {}
    for regime in REGIMES:
        subset = [r for r in gen_rows if r["regime"] == regime]
        generalization[regime] = {
            "train": _round(mean(float(r["f1_macro_treino_log"]) for r in subset)),
            "val": _round(mean(float(r["f1_macro_val"]) for r in subset)),
            "test": _round(mean(float(r["f1_macro_teste"]) for r in subset)),
        }

    summary = {}
    for row in _read_csv(tables_dir / "09_metricas_resumo_cinco_sementes.csv"):
        if row["particao"] != "teste":
            continue
        summary[row["regime"]] = {
            "f1": _round(float(row["f1_macro_mean"])),
            "accuracy": _round(float(row["accuracy_mean"])),
            "rocAuc": _round(float(row["roc_auc_mean"])),
            "ap": _round(float(row["ap_mean"])),
            "recallPos": _round(float(row["recall_pos_mean"])),
            "recallNeg": _round(float(row["recall_neg_mean"])),
            "precisionPos": _round(float(row["precisao_pos_mean"])),
            "brier": _round(float(row["brier_maioria_mean"])),
            "mseVotes": _round(float(row["mse_fracao_votos_mean"])),
        }

    contrasts = []
    for row in _read_csv(tables_dir / "14_contrastes_bootstrap.csv"):
        contrasts.append(
            {
                "label": row["contraste"],
                "delta": _round(float(row["delta"])),
                "ciLow": _round(float(row["ic95_inferior"])),
                "ciHigh": _round(float(row["ic95_superior"])),
                "seedsWon": int(row["seeds_com_ganho"]),
                "nSeeds": int(row["n_seeds"]),
                "nBootstrap": int(row["n_bootstrap"]),
            }
        )

    ece_rows = _read_csv(tables_dir / "19_calibracao_ece.csv")
    ece = {
        "fracao": {
            regime: _round(mean(float(r["ece_fracao"]) for r in ece_rows if r["regime"] == regime))
            for regime in REGIMES
        },
        "maioria": {
            regime: _round(mean(float(r["ece_maioria"]) for r in ece_rows if r["regime"] == regime))
            for regime in REGIMES
        },
    }

    cal_rows = _read_csv(tables_dir / "18_calibracao_faixas.csv")
    cal_bins = {}
    for regime in REGIMES:
        points = []
        for idx in range(10):
            subset = [r for r in cal_rows if r["regime"] == regime and int(r["faixa"]) == idx and int(r["n"]) > 0]
            total_n = sum(int(r["n"]) for r in subset)
            if total_n == 0:
                continue
            points.append(
                {
                    "bin": idx,
                    "n": round(total_n / len(SEEDS)),
                    "score": _round(sum(float(r["escore_medio"]) * int(r["n"]) for r in subset) / total_n),
                    "fracao": _round(sum(float(r["fracao_media"]) * int(r["n"]) for r in subset) / total_n),
                    "maioria": _round(sum(float(r["maioria_media"]) * int(r["n"]) for r in subset) / total_n),
                }
            )
        cal_bins[regime] = points

    strata_perf = _read_csv(tables_dir / "20_desempenho_por_estrato.csv")
    strata_net = _read_csv(tables_dir / "21_erros_pareados_por_estrato.csv")
    strata = {}
    for kind, order in (
        ("margem", ("até 0,10", "0,10–0,25", "acima de 0,25")),
        ("faixa_votos", ("5–9", "10–19", "20 ou mais")),
    ):
        entries = []
        for label in order:
            f1_by_regime = {}
            count = 0
            for regime in REGIMES:
                subset = [
                    r for r in strata_perf
                    if r["estrato"] == kind and r["faixa"] == label and r["regime"] == regime
                ]
                count = int(subset[0]["n"])
                f1_by_regime[regime] = _round(mean(float(r["f1_macro"]) for r in subset))
            net_smooth = [
                r for r in strata_net
                if r["estrato"] == kind and r["faixa"] == label and r["contraste"] == "soft − smooth"
            ]
            net_hard = [
                r for r in strata_net
                if r["estrato"] == kind and r["faixa"] == label and r["contraste"] == "soft − hard"
            ]
            entries.append(
                {
                    "label": label,
                    "n": count,
                    "f1": f1_by_regime,
                    "netSoftSmooth": _round(mean(float(r["saldo"]) for r in net_smooth), 1),
                    "netSoftHard": _round(mean(float(r["saldo"]) for r in net_hard), 1),
                }
            )
        strata[kind] = entries

    thresh_rows = _read_csv(tables_dir / "22_varredura_limiar_validacao.csv")
    grouped_thresh: dict[tuple[str, int], list[float]] = {}
    for row in thresh_rows:
        step = round(float(row["limiar"]) * 100)
        if step % 2 == 0:
            grouped_thresh.setdefault((row["regime"], step), []).append(float(row["f1_macro"]))
    steps = sorted({step for _, step in grouped_thresh})
    thresholds = {
        "values": [round(step / 100, 2) for step in steps],
        "f1": {
            regime: [_round(mean(grouped_thresh[(regime, step)])) for step in steps]
            for regime in REGIMES
        },
    }

    return {
        "cohorts": cohorts,
        "voting": voting,
        "loss": {"epochs": epochs, "mean": loss_mean, "seeds": loss_seeds},
        "generalization": generalization,
        "summary": summary,
        "contrasts": contrasts,
        "calibration": {"ece": ece, "bins": cal_bins},
        "strata": strata,
        "thresholds": thresholds,
    }


def read_study(results_zip: Path, assets_dir: Path, eval_tables_dir: Path | None = None) -> dict:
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

    is_reference = digest.hexdigest() == RESULTS_REFERENCE
    tables_path = eval_tables_dir if eval_tables_dir is not None else (EVAL_TABLES_DIR if is_reference else None)
    analysis = read_analysis(tables_path) if tables_path is not None else None

    return {
        "count": len(reference),
        "results": results,
        "means": {
            regime: mean(result[regime]["f1"] for result in results.values())
            for regime in REGIMES
        },
        "samples": examples,
        "ci": [0.00619504, 0.01082015] if is_reference else None,
        "analysis": analysis,
    }
