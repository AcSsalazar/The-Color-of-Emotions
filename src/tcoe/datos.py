"""Carga de los packs de tensores (.pt) generados en los notebooks 3.2 y 3.3.

Cada archivo `{split}_tensors.pt` es un diccionario con:
    x             tensor [N, 3, alto, frames]  (ya normalizado con z-score por canal)
    y             tensor [N] de etiquetas
    class_to_idx  mapeo nombre de clase -> índice
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchaudio import transforms as T

SPLITS = ("train", "val", "test")


def cargar_pack(carpeta: Path, split: str) -> dict:
    ruta = Path(carpeta) / f"{split}_tensors.pt"
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}.\n"
            "Revisa configs/plataformas.yaml o define TCOE_DATOS con la carpeta que "
            "contiene los conjuntos de tensores (python -m tcoe.rutas para diagnosticar)."
        )
    return torch.load(ruta, map_location="cpu", weights_only=False)


class TensorPackDataset(Dataset):
    """Igual que en los notebooks 4.3/4.4: SpecAugment opcional, solo para train."""

    def __init__(self, pack: dict, augment: bool = False, freq_mask: int = 3, time_mask: int = 1):
        self.x = pack["x"].float()
        self.y = pack["y"].long()
        self.augment = augment
        if augment:
            self.spec_aug = nn.Sequential(
                T.FrequencyMasking(freq_mask_param=freq_mask),
                T.TimeMasking(time_mask_param=time_mask),
            )

    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, idx):
        x = self.x[idx]
        if self.augment:
            x = self.spec_aug(x)
        return x, self.y[idx]


def cargar_conjunto(carpeta: Path) -> tuple[dict, list[str]]:
    """Carga train/val/test y devuelve (packs, nombres_de_clase)."""
    packs = {s: cargar_pack(carpeta, s) for s in SPLITS}
    class_to_idx = packs["train"]["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    clases = [idx_to_class[i] for i in sorted(idx_to_class)]
    return packs, clases

