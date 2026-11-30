"""Fixtures compartidas: packs de tensores sintéticos con la misma estructura
que los generados en los notebooks 3.2 y 3.3 (x, y, class_to_idx)."""

from __future__ import annotations

import pytest
import torch

CLASES = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]


def crear_conjunto(carpeta, alto: int, n: dict[str, int] | None = None, semilla: int = 0) -> None:
    """Escribe train/val/test_tensors.pt con un poco de señal por clase."""
    n = n or {"train": 70, "val": 28, "test": 28}
    g = torch.Generator().manual_seed(semilla)
    carpeta.mkdir(parents=True, exist_ok=True)
    for split, cantidad in n.items():
        y = torch.arange(cantidad) % len(CLASES)
        x = torch.randn(cantidad, 3, alto, 51, generator=g) + y.view(-1, 1, 1, 1) * 0.5
        torch.save({"x": x, "y": y, "class_to_idx": {c: i for i, c in enumerate(CLASES)}},
                   carpeta / f"{split}_tensors.pt")


@pytest.fixture
def datos_sinteticos(tmp_path):
    """Raíz de datos con los dos conjuntos (mdc y mfcc) en miniatura."""
    raiz = tmp_path / "datos"
    crear_conjunto(raiz / "split_pytorch_tensors", alto=60)
    crear_conjunto(raiz / "split_pytorch_tensors_mfcc", alto=13)
    return raiz


@pytest.fixture(autouse=True)
def entorno_limpio(monkeypatch):
    """Ninguna prueba depende de las variables del entorno de quien las corre."""
    for var in ("TCOE_PLATAFORMA", "TCOE_DATOS", "TCOE_SALIDAS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("WANDB_MODE", "disabled")
