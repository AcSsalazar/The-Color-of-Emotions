"""Entrenamiento del EmotionCGRU con seguimiento en Weights & Biases.

Es el bucle de los notebooks 4.3 y 4.4 convertido en script, para poder
dejarlo corriendo horas en Camber (o Kaggle/local) sin depender de una
sesión de Colab abierta.

Ejemplos:
    python -m tcoe.entrenar --config configs/experimentos/bigru_mfcc.yaml
    python -m tcoe.entrenar --config configs/experimentos/bigru_mdc.yaml --runs run3 --epocas 100
    python -m tcoe.entrenar --config ... --sin-wandb          # prueba rápida sin W&B

W&B: autentícate una vez con `wandb login` o define WANDB_API_KEY.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from tcoe.datos import TensorPackDataset, cargar_conjunto
from tcoe.modelo import EmotionCGRU
from tcoe.rutas import carpeta_conjunto, carpeta_salidas, plataforma


# ─── Utilidades ──────────────────────────────────────────────────────────────

def fijar_semilla(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EarlyStopping:
    """Detiene el entrenamiento cuando la métrica deja de mejorar (modo 'max' para F1)."""

    def __init__(self, paciencia: int = 8, min_delta: float = 1e-4):
        self.paciencia, self.min_delta = paciencia, min_delta
        self.mejor, self.contador = None, 0

    def paso(self, metrica: float) -> bool:
        if self.mejor is None or metrica > self.mejor + self.min_delta:
            self.mejor, self.contador = metrica, 0
            return False
        self.contador += 1
        print(f"  Early stopping: {self.contador}/{self.paciencia} (mejor={self.mejor:.4f})")
        return self.contador >= self.paciencia


def pesos_de_clase(y: torch.Tensor, n_clases: int) -> torch.Tensor:
    """total / (n_clases · conteo): más peso a las clases con menos muestras."""
    conteo = Counter(y.numpy().tolist())
    total = len(y)
    return torch.tensor([total / (n_clases * conteo.get(i, 1)) for i in range(n_clases)], dtype=torch.float)


def entrenar_epoca(modelo, loader, criterio, optimizador, dispositivo, max_grad_norm):
    modelo.train()
    perdida, aciertos = 0.0, 0
    for x, y in loader:
        x, y = x.to(dispositivo), y.to(dispositivo)
        optimizador.zero_grad()
        salida = modelo(x)
        loss = criterio(salida, y)
        loss.backward()
        if max_grad_norm:
            nn.utils.clip_grad_norm_(modelo.parameters(), max_grad_norm)
        optimizador.step()
        perdida += loss.item() * x.size(0)
        aciertos += (salida.argmax(1) == y).sum().item()
    n = len(loader.dataset)
    return perdida / n, aciertos / n


@torch.no_grad()
def evaluar(modelo, loader, criterio, dispositivo):
    modelo.eval()
    perdida, reales, predichas = 0.0, [], []
    for x, y in loader:
        x, y = x.to(dispositivo), y.to(dispositivo)
        salida = modelo(x)
        perdida += criterio(salida, y).item() * x.size(0)
        reales.append(y.cpu().numpy())
        predichas.append(salida.argmax(1).cpu().numpy())
    reales, predichas = np.concatenate(reales), np.concatenate(predichas)
    return (perdida / len(loader.dataset), accuracy_score(reales, predichas),
            f1_score(reales, predichas, average="macro", zero_division=0), reales, predichas)


def figura_confusion(cm: np.ndarray, clases: list[str], titulo: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=clases).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, values_format="d", colorbar=False)
    ax.set_title(titulo)
    fig.tight_layout()
    return fig


# ─── Un experimento ──────────────────────────────────────────────────────────

def correr_experimento(run: dict, cfg: dict, packs: dict, clases: list[str], salidas: Path,
                       dispositivo: torch.device, usar_wandb: bool, num_workers: int) -> dict:
    from torch.utils.data import DataLoader

    ent = cfg["entrenamiento"]
    nombre = run["nombre"]
    fijar_semilla(ent["semilla"])

    pin = dispositivo.type == "cuda"
    sa = ent.get("spec_augment", {})
    train_ds = TensorPackDataset(packs["train"], augment=ent["augment_online"],
                                 freq_mask=sa.get("freq_mask", 3), time_mask=sa.get("time_mask", 1))
    train = DataLoader(train_ds, batch_size=ent["batch_size"], shuffle=True,
                       num_workers=num_workers, pin_memory=pin)
    val = DataLoader(TensorPackDataset(packs["val"]), batch_size=ent["batch_size"],
                     num_workers=num_workers, pin_memory=pin)
    test = DataLoader(TensorPackDataset(packs["test"]), batch_size=ent["batch_size"],
                      num_workers=num_workers, pin_memory=pin)

    alto = packs["train"]["x"].shape[2]
    modelo = EmotionCGRU(num_classes=len(clases), alto_entrada=alto,
                         classifier_dropout=run["classifier_dropout"]).to(dispositivo)
    pesos = pesos_de_clase(packs["train"]["y"], len(clases)).to(dispositivo) if run["pesos_clase"] else None
    criterio = nn.CrossEntropyLoss(weight=pesos, label_smoothing=ent["label_smoothing"])
    optimizador = AdamW(modelo.parameters(), lr=run["lr"], weight_decay=run["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizador, mode="max", factor=0.5, patience=2)
    parada = EarlyStopping(paciencia=ent["paciencia_early_stop"])

    config_run = {
        **{k: v for k, v in run.items() if k != "nombre"},
        "conjunto": cfg["conjunto"],
        "forma_entrada": list(packs["train"]["x"].shape[1:]),
        "label_smoothing": ent["label_smoothing"],
        "batch_size": ent["batch_size"],
        "epocas": ent["epocas"],
        "paciencia_early_stop": ent["paciencia_early_stop"],
        "max_grad_norm": ent["max_grad_norm"],
        "augment_online": ent["augment_online"],
        "modelo": "EmotionCGRU",
        "plataforma": plataforma(),
        "dispositivo": torch.cuda.get_device_name(0) if dispositivo.type == "cuda" else "cpu",
    }

    wb = None
    if usar_wandb:
        import wandb
        wb = wandb.init(project=cfg["wandb"]["proyecto"], group=cfg["wandb"]["grupo"],
                        name=nombre, config=config_run, reinit="finish_previous")

    print(f"\n{'=' * 70}\n  {nombre}\n  {json.dumps({k: run[k] for k in run if k != 'nombre'})}\n{'=' * 70}")

    ruta_ckpt = salidas / f"{nombre}_best.pth"
    mejor_f1, mejor_epoca, mejor_estado = -1.0, 0, None
    for epoca in range(1, ent["epocas"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = entrenar_epoca(modelo, train, criterio, optimizador, dispositivo, ent["max_grad_norm"])
        va_loss, va_acc, va_f1, _, _ = evaluar(modelo, val, criterio, dispositivo)
        scheduler.step(va_f1)
        lr = optimizador.param_groups[0]["lr"]
        print(f"[{time.strftime('%H:%M:%S')}] Época {epoca:02d}/{ent['epocas']} | "
              f"train {tr_loss:.4f}/{tr_acc:.4f} | val {va_loss:.4f}/{va_acc:.4f} f1 {va_f1:.4f} | "
              f"lr {lr:.1e} | {time.time() - t0:.1f}s")
        if wb:
            wb.log({"train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss,
                    "val_acc": va_acc, "val_macro_f1": va_f1, "lr": lr}, step=epoca)
        if va_f1 > mejor_f1:
            mejor_f1, mejor_epoca = va_f1, epoca
            mejor_estado = copy.deepcopy(modelo.state_dict())
            torch.save(mejor_estado, ruta_ckpt)
        if parada.paso(va_f1):
            print(f"  Early stopping en la época {epoca} (mejor val_f1={mejor_f1:.4f})")
            break

    # Evaluación en test, una sola vez, con el mejor modelo según val macro-F1
    modelo.load_state_dict(mejor_estado)
    _, te_acc, te_f1, reales, predichas = evaluar(modelo, test, criterio, dispositivo)
    reporte = classification_report(reales, predichas, target_names=clases, output_dict=True, zero_division=0)
    cm = confusion_matrix(reales, predichas, labels=list(range(len(clases))))
    print(f"\n--- TEST [{nombre}] mejor_época={mejor_epoca}  val_f1={mejor_f1:.4f}  "
          f"test_f1={te_f1:.4f}  test_acc={te_acc:.4f}")
    print(classification_report(reales, predichas, target_names=clases, zero_division=0))

    fig = figura_confusion(cm, clases, f"Matriz de confusión — {nombre}")
    fig.savefig(salidas / f"{nombre}_confusion.png", dpi=120)

    if wb:
        import wandb
        artefacto = wandb.Artifact(name=f"model_{nombre}", type="model")
        artefacto.add_file(str(ruta_ckpt))
        wb.log_artifact(artefacto)
        wb.log({
            "test_macro_f1": te_f1,
            "test_acc": te_acc,
            "confusion_matrix": wandb.Image(fig),
            "classification_report": wandb.Table(
                columns=["class", "precision", "recall", "f1-score", "support"],
                data=[[c, reporte[c]["precision"], reporte[c]["recall"], reporte[c]["f1-score"],
                       int(reporte[c]["support"])] for c in clases]),
        })
        wb.summary.update({"best_epoch": mejor_epoca, "best_val_f1": mejor_f1})
        wb.finish()

    import matplotlib.pyplot as plt
    plt.close(fig)

    return {
        "run": nombre, "conjunto": cfg["conjunto"], "mejor_epoca": mejor_epoca,
        "val_macro_f1": round(mejor_f1, 4), "test_macro_f1": round(te_f1, 4),
        "test_acc": round(te_acc, 4), "n_test": int(len(reales)),
        "f1_por_clase": {c: round(reporte[c]["f1-score"], 4) for c in clases},
        "matriz_confusion": cm.tolist(), "clases": clases, "config": config_run,
    }


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description="Entrena el EmotionCGRU (The Color of Emotions).")
    p.add_argument("--config", required=True, help="YAML en configs/experimentos/")
    p.add_argument("--runs", nargs="*", help="Prefijos de los runs a ejecutar (por defecto: todos)")
    p.add_argument("--epocas", type=int, help="Sobrescribe el número de épocas")
    p.add_argument("--datos", help="Carpeta del conjunto (si no, se resuelve con configs/plataformas.yaml)")
    p.add_argument("--sin-wandb", action="store_true", help="No registrar en Weights & Biases")
    p.add_argument("--workers", type=int, default=2, help="num_workers de los DataLoaders")
    args = p.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.epocas:
        cfg["entrenamiento"]["epocas"] = args.epocas
    runs = cfg["runs"]
    if args.runs:
        runs = [r for r in runs if any(r["nombre"].startswith(pref) for pref in args.runs)]
        if not runs:
            p.error(f"Ningún run empieza por {args.runs}")

    carpeta = Path(args.datos) if args.datos else carpeta_conjunto(cfg["conjunto"])
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nombre_cfg = Path(args.config).stem
    salidas = carpeta_salidas() / nombre_cfg
    salidas.mkdir(parents=True, exist_ok=True)

    print(f"Plataforma: {plataforma()} | Dispositivo: {dispositivo} | Datos: {carpeta}")
    print(f"Salidas: {salidas}")
    packs, clases = cargar_conjunto(carpeta)
    print(f"Clases: {clases} | forma: {tuple(packs['train']['x'].shape[1:])} | "
          f"train/val/test: {[len(packs[s]['y']) for s in ('train', 'val', 'test')]}")

    resultados = [correr_experimento(r, cfg, packs, clases, salidas, dispositivo,
                                     not args.sin_wandb, args.workers) for r in runs]

    ruta_resumen = salidas / "resumen.json"
    with open(ruta_resumen, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    print(f"\n{'=' * 70}\n  RESUMEN ({ruta_resumen})\n{'=' * 70}")
    for r in sorted(resultados, key=lambda r: r["test_macro_f1"], reverse=True):
        print(f"  {r['run']:<32} val_f1={r['val_macro_f1']:.4f}  test_f1={r['test_macro_f1']:.4f}  "
              f"test_acc={r['test_acc']:.4f}  (época {r['mejor_epoca']})")
    return resultados


if __name__ == "__main__":
    main()
