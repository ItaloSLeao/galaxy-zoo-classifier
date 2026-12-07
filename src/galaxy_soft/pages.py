"""Build the static GitHub Pages bundle for the Galaxy Zoo 2 demo."""

from __future__ import annotations

import argparse
import io
import json
import math
import pickle
import shutil
import struct
from collections import OrderedDict
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from galaxy_soft.study import REGIMES, SEEDS, WEB_ROOT, read_study

TENSOR_SPEC = (
    ("features.0.weight", (16, 3, 3, 3), (27, 9, 3, 1), 432),
    ("features.0.bias", (16,), (1,), 16),
    ("features.3.weight", (32, 16, 3, 3), (144, 9, 3, 1), 4608),
    ("features.3.bias", (32,), (1,), 32),
    ("classifier.weight", (1, 512), (512, 1), 512),
    ("classifier.bias", (1,), (1,), 1),
)
MODEL_FLOATS = sum(count for _, _, _, count in TENSOR_SPEC)
SKIPPED_ASSET_SUFFIXES = {".json", ".zip"}


class _FloatStorage:
    pass


def _rebuild_tensor_v2(
    storage: tuple[str, int],
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool,
    backward_hooks: object,
) -> dict[str, object]:
    return {
        "storage": storage,
        "offset": storage_offset,
        "size": tuple(size),
        "stride": tuple(stride),
    }


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor_v2
        if (module, name) == ("torch", "FloatStorage"):
            return _FloatStorage
        raise ValueError(f"Símbolo não suportado no checkpoint: {module}.{name}")

    def persistent_load(self, pid: object) -> tuple[str, int]:
        if (
            not isinstance(pid, tuple)
            or len(pid) != 5
            or pid[0] != "storage"
            or pid[1] is not _FloatStorage
        ):
            raise ValueError("Armazenamento de tensor não suportado no checkpoint.")
        return str(pid[2]), int(pid[4])


def read_checkpoint_weights(payload: bytes) -> bytes:
    with ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        data_pkl = next((name for name in names if name.endswith("/data.pkl")), None)
        if data_pkl is None:
            raise ValueError("Checkpoint sem data.pkl.")
        prefix = data_pkl[: -len("data.pkl")]
        byteorder_path = f"{prefix}byteorder"
        if byteorder_path in names and archive.read(byteorder_path).strip() != b"little":
            raise ValueError("Ordem de bytes não suportada no checkpoint.")

        state = _CheckpointUnpickler(io.BytesIO(archive.read(data_pkl))).load()
        if not isinstance(state, dict):
            raise ValueError("Estado de pesos inválido no checkpoint.")

        chunks = []
        for key, expected_size, expected_stride, expected_count in TENSOR_SPEC:
            tensor = state.get(key)
            if not isinstance(tensor, dict):
                raise ValueError(f"Tensor ausente no checkpoint: {key}")
            storage_key, storage_count = tensor["storage"]
            if (
                tensor["offset"] != 0
                or tensor["size"] != expected_size
                or tensor["stride"] != expected_stride
                or storage_count != expected_count
            ):
                raise ValueError(f"Formato inesperado para o tensor {key}.")
            raw = archive.read(f"{prefix}data/{storage_key}")
            if len(raw) != expected_count * 4:
                raise ValueError(f"Tamanho inválido para o tensor {key}.")
            values = struct.unpack(f"<{expected_count}f", raw)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Peso não finito encontrado em {key}.")
            chunks.append(raw)

    return b"".join(chunks)


def export_weights(checkpoints_dir: Path) -> bytes:
    chunks = []
    source_commit = None
    for seed in SEEDS:
        with ZipFile(checkpoints_dir / f"gz2_treino_final_seed_{seed}.zip") as archive:
            commit = archive.read("code_commit.txt").decode("ascii").strip()
            if source_commit is None:
                source_commit = commit
            if commit != source_commit:
                raise ValueError(f"O código de treino da semente {seed} difere das anteriores.")

            for regime in REGIMES:
                payload = archive.read(f"{regime}_seed_{seed}.pt")
                chunks.append(read_checkpoint_weights(payload))

    return b"".join(chunks)


def build_site(
    output_dir: Path,
    checkpoints_dir: Path,
    results_zip: Path,
    web_root: Path = WEB_ROOT,
) -> None:
    study = read_study(results_zip, web_root / "assets")
    weights = export_weights(checkpoints_dir)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "assets").mkdir(parents=True)
    (output_dir / "data").mkdir(parents=True)

    index_html = (web_root / "index.html").read_text(encoding="utf-8")
    marker = '<html lang="pt-BR">'
    if marker not in index_html:
        raise ValueError("Marcador <html> esperado não encontrado em index.html.")
    static_html = index_html.replace(marker, '<html lang="pt-BR" data-demo-mode="static">', 1)
    (output_dir / "index.html").write_text(static_html, encoding="utf-8")

    for path in web_root.glob("*"):
        if path.is_file() and path.suffix in {".css", ".js"}:
            shutil.copy2(path, output_dir / path.name)

    for path in (web_root / "assets").iterdir():
        if path.is_file() and path.suffix not in SKIPPED_ASSET_SUFFIXES:
            shutil.copy2(path, output_dir / "assets" / path.name)

    (output_dir / "data" / "results.json").write_text(
        json.dumps(study, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "data" / "weights.bin").write_bytes(weights)
    (output_dir / ".nojekyll").write_text("", encoding="utf-8")


def main() -> None:
    data_dir = Path(__file__).resolve().parents[2] / "artifacts"
    parser = argparse.ArgumentParser(description="Gera os arquivos estáticos da demo para GitHub Pages.")
    parser.add_argument("--checkpoints-dir", type=Path, default=data_dir / "checkpoints")
    parser.add_argument(
        "--results-zip",
        type=Path,
        default=data_dir / "gz2_test_final" / "gz2_resultados_teste_42_46.zip",
    )
    parser.add_argument("--output", type=Path, default=Path("_site"))
    args = parser.parse_args()

    try:
        build_site(args.output, args.checkpoints_dir, args.results_zip)
    except (OSError, BadZipFile, KeyError, ValueError, struct.error, pickle.UnpicklingError) as error:
        parser.exit(1, f"Não foi possível gerar a demo estática: {error}\n")


if __name__ == "__main__":
    main()
