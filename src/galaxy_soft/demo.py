"""Serve the Galaxy Zoo 2 demonstration on the local machine."""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zipfile import BadZipFile, ZipFile

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from galaxy_soft.model import SpiralCNN
from galaxy_soft.study import REGIMES, RESULTS_REFERENCE, SEEDS, WEB_ROOT, read_study

MAX_BYTES = 12_000_000
MAX_PIXELS = 25_000_000
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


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


def predict_with_map(model: SpiralCNN, pixels: torch.Tensor) -> tuple[float, str]:
    conv_maps = model.features[:5](pixels)
    pooled = model.features[5](conv_maps).flatten(start_dim=1)
    logit = model.classifier(pooled).squeeze(-1).item()

    weights = model.classifier.weight.view(1, 32, 4, 4)
    spatial_weights = F.interpolate(weights, size=(64, 64), mode="bilinear", align_corners=False)
    sign = 1.0 if logit >= 0 else -1.0
    cam = torch.relu((conv_maps * spatial_weights).sum(dim=1, keepdim=True) * sign)

    kernel = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=cam.dtype) / 16.0
    cam = F.conv2d(F.pad(cam, (1, 1, 1, 1), mode="replicate"), kernel.view(1, 1, 3, 3)).squeeze()

    flat = cam.flatten()
    scale = torch.quantile(flat, 0.995).item() or flat.max().item()
    if scale > 1e-7:
        quantized = (cam * (255.0 / scale)).round().clamp(0, 255).to(torch.uint8)
    else:
        quantized = torch.zeros((64, 64), dtype=torch.uint8)
    encoded = base64.b64encode(bytes(quantized.numpy().tobytes())).decode("ascii")
    return logit, encoded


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
        def reply(
            self,
            code: int,
            payload: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("X-Content-Type-Options", "nosniff")
                if extra_headers:
                    for name, value in extra_headers.items():
                        self.send_header(name, value)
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
            content_type = mime or ("audio/mpeg" if path.suffix == ".mp3" else "application/octet-stream")
            data = path.read_bytes()
            range_header = self.headers.get("Range")
            if range_header and range_header.startswith("bytes=") and data:
                spec = range_header[6:].split(",", 1)[0].strip()
                start_str, sep, end_str = spec.partition("-")
                if sep and (start_str or end_str):
                    try:
                        total = len(data)
                        if start_str:
                            start = int(start_str)
                            end = min(int(end_str), total - 1) if end_str else total - 1
                        else:
                            length = min(int(end_str), total)
                            start = total - length
                            end = total - 1
                        if 0 <= start <= end < total:
                            self.reply(
                                HTTPStatus.PARTIAL_CONTENT,
                                data[start : end + 1],
                                content_type,
                                {
                                    "Accept-Ranges": "bytes",
                                    "Content-Range": f"bytes {start}-{end}/{total}",
                                },
                            )
                            return
                        self.reply(
                            HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                            b"",
                            content_type,
                            {"Content-Range": f"bytes */{total}"},
                        )
                        return
                    except ValueError:
                        pass

            self.reply(HTTPStatus.OK, data, content_type, {"Accept-Ranges": "bytes"})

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
                predictions = [predict_with_map(models[seed][regime], pixels) for regime in REGIMES]
            logits = [logit for logit, _ in predictions]
            maps = [attention for _, attention in predictions]
            self.json_reply(HTTPStatus.OK, {"logits": logits, "maps": maps, "mapSize": 64})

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
