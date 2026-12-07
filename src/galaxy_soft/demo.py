"""Serve the Galaxy Zoo 2 demonstration on the local machine."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import mean
from urllib.parse import parse_qs, urlsplit
from zipfile import BadZipFile, ZipFile

import torch
from PIL import Image, UnidentifiedImageError

from galaxy_soft.model import SpiralCNN

SEEDS = tuple(range(42, 47))
REGIMES = ("soft", "hard", "smooth")
MAX_BYTES = 12_000_000
MAX_PIXELS = 25_000_000
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
WEB_ROOT = Path(__file__).resolve().parents[2] / "demo" / "galaxy-zoo"
RESULTS_REFERENCE = "f9326da1e7a0ac87040e68b6318ef86c6874f3cf59283907a6be761065278f63"


def load_models(checkpoints_dir: Path) -> dict[int, dict[str, SpiralCNN]]:
    models = {}
    source_commit = None
    for seed in SEEDS:
        with ZipFile(checkpoints_dir / f"gz2_treino_final_seed_{seed}.zip") as archive:
            commit = archive.read("code_commit.txt").decode("ascii").strip()
            if source_commit is None:
                source_commit = commit
            if commit != source_commit:
                raise ValueError(f"O código de treino da semente {seed} difere das anteriores.")

            models[seed] = {}
            for regime in REGIMES:
                payload = archive.read(f"{regime}_seed_{seed}.pt")
                weights = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                model = SpiralCNN()
                model.load_state_dict(weights)
                models[seed][regime] = model.eval()

    return models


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
                {**sample, "image": f"/assets/{galaxy_id}", "fraction": fraction, "votes": votes}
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


def image_tensor(payload: bytes) -> torch.Tensor:
    with Image.open(io.BytesIO(payload)) as source:
        if source.format not in IMAGE_FORMATS:
            raise ValueError("Envie um JPG, PNG ou WebP válido.")
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("A imagem tem mais de 25 megapixels.")
        image = source.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)

    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    tensor = pixels.reshape(128, 128, 3).permute(2, 0, 1).float().div(255)
    return tensor.unsqueeze(0)


def handler_for(web_root: Path, models: dict, study: dict) -> type[BaseHTTPRequestHandler]:
    allowed = {"/": web_root / "index.html"}
    for path in web_root.glob("*"):
        if path.suffix in {".css", ".js"}:
            allowed["/" + path.name] = path
    for path in (web_root / "assets").iterdir():
        if path.is_file() and path.suffix not in {".json", ".txt"}:
            allowed["/assets/" + path.name] = path

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, payload: bytes, content_type: str) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def json_reply(self, code: int, value: dict) -> None:
            payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.reply(code, payload, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            route = urlsplit(self.path).path
            if route == "/api/results":
                self.json_reply(HTTPStatus.OK, study)
                return

            path = allowed.get(route)
            if path is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            mime, _ = mimetypes.guess_type(path.name)
            self.reply(HTTPStatus.OK, path.read_bytes(), mime or "application/octet-stream")

        def do_POST(self) -> None:
            url = urlsplit(self.path)
            if url.path != "/api/predict":
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            try:
                seed_values = parse_qs(url.query).get("seed", [])
                if len(seed_values) != 1 or int(seed_values[0]) not in models:
                    raise ValueError("Selecione uma semente entre 42 e 46.")
                seed = int(seed_values[0])
                if self.headers.get_content_type() not in IMAGE_TYPES:
                    raise ValueError("Envie um JPG, PNG ou WebP.")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BYTES:
                    raise ValueError("Escolha uma imagem de até 12 MB.")
                pixels = image_tensor(self.rfile.read(length))
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
                self.json_reply(HTTPStatus.BAD_REQUEST, {"error": "O arquivo de imagem é inválido."})
                return
            except ValueError as error:
                self.json_reply(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                return

            with torch.inference_mode():
                logits = [models[seed][regime](pixels).item() for regime in REGIMES]
            self.json_reply(HTTPStatus.OK, {"logits": logits})

    return Handler


def main() -> None:
    data_dir = Path(__file__).resolve().parents[2] / "artifacts"
    parser = argparse.ArgumentParser(description="Abre a demo local do Galaxy Zoo 2.")
    parser.add_argument("--checkpoints-dir", type=Path, default=data_dir / "checkpoints")
    parser.add_argument(
        "--results-zip",
        type=Path,
        default=data_dir / "gz2_test_final" / "gz2_resultados_teste_42_46.zip",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if not 0 <= args.port < 65536:
        parser.error("--port deve ser um número entre 0 e 65535.")

    try:
        torch.set_num_threads(2)
        models = load_models(args.checkpoints_dir)
        study = read_study(args.results_zip, WEB_ROOT / "assets")
        handler = handler_for(WEB_ROOT, models, study)
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"Galaxy Zoo 2: http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    except (OSError, BadZipFile, KeyError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Não foi possível iniciar a demo: {error}\n")


if __name__ == "__main__":
    main()
