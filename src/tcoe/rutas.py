"""Detección de plataforma y resolución de rutas.

Los notebooks asumen Colab + Google Drive (`/content/drive/MyDrive/...`).
Este módulo permite que el mismo código corra en Colab, Kaggle, Camber o local
leyendo las rutas de `configs/plataformas.yaml`.

Uso:
    from tcoe.rutas import plataforma, carpeta_conjunto, carpeta_salidas
    print(plataforma())                 # 'camber'
    carpeta_conjunto("mfcc")            # Path('/home/.../datos/tcoe/split_pytorch_tensors_mfcc')

Variables de entorno (opcionales):
    TCOE_PLATAFORMA  fuerza la plataforma: colab | kaggle | camber | local
    TCOE_DATOS       carpeta raíz de los datos (ignora el YAML)
    TCOE_SALIDAS     carpeta de checkpoints y resultados (ignora el YAML)
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

RAIZ_REPO = Path(__file__).resolve().parents[2]
CONFIG_PLATAFORMAS = RAIZ_REPO / "configs" / "plataformas.yaml"
PLATAFORMAS = ("colab", "kaggle", "camber", "local")


def plataforma() -> str:
    """Devuelve la plataforma actual."""
    forzada = os.environ.get("TCOE_PLATAFORMA", "").strip().lower()
    if forzada:
        if forzada not in PLATAFORMAS:
            raise ValueError(f"TCOE_PLATAFORMA='{forzada}' no es válida; usa una de {PLATAFORMAS}")
        return forzada
    if "COLAB_RELEASE_TAG" in os.environ or (Path("/content").is_dir() and Path("/opt/google").is_dir()):
        return "colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle").is_dir():
        return "kaggle"
    if Path("/camber").exists() or "camber" in os.environ.get("JUPYTERHUB_API_URL", "").lower():
        return "camber"
    return "local"


@lru_cache(maxsize=1)
def _config() -> dict:
    with open(CONFIG_PLATAFORMAS, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ruta(valor: str) -> Path:
    p = Path(os.path.expanduser(valor))
    return p if p.is_absolute() else (RAIZ_REPO / p).resolve()


def carpeta_datos() -> Path:
    if os.environ.get("TCOE_DATOS"):
        return _ruta(os.environ["TCOE_DATOS"])
    return _ruta(_config()[plataforma()]["datos"])


def carpeta_salidas(crear: bool = True) -> Path:
    if os.environ.get("TCOE_SALIDAS"):
        p = _ruta(os.environ["TCOE_SALIDAS"])
    else:
        p = _ruta(_config()[plataforma()]["salidas"])
    if crear:
        p.mkdir(parents=True, exist_ok=True)
    return p


def carpeta_conjunto(nombre: str) -> Path:
    """Carpeta con train/val/test_tensors.pt para un conjunto ('mdc' o 'mfcc')."""
    conjuntos = _config()["conjuntos"]
    if nombre not in conjuntos:
        raise KeyError(f"Conjunto '{nombre}' desconocido; opciones: {list(conjuntos)}")
    return carpeta_datos() / conjuntos[nombre]


if __name__ == "__main__":
    print(f"Plataforma : {plataforma()}")
    print(f"Datos      : {carpeta_datos()}")
    print(f"Salidas    : {carpeta_salidas(crear=False)}")
    for c in _config()["conjuntos"]:
        ruta = carpeta_conjunto(c)
        print(f"  {c:<5} -> {ruta}  {'✓' if ruta.is_dir() else '(no existe todavía)'}")
