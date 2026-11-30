import json
from pathlib import Path

import pytest
import torch

from tcoe import entrenar
from tcoe.datos import TensorPackDataset, cargar_conjunto

RAIZ = Path(__file__).resolve().parents[1]
CONFIGS = RAIZ / "configs" / "experimentos"


# ─── Piezas sueltas ──────────────────────────────────────────────────────────

def test_pesos_de_clase_favorecen_la_clase_minoritaria():
    y = torch.tensor([0] * 90 + [1] * 10)
    pesos = entrenar.pesos_de_clase(y, 2)
    assert pesos[1] > pesos[0]
    assert pesos.tolist() == pytest.approx([100 / (2 * 90), 100 / (2 * 10)])


def test_early_stopping_espera_la_paciencia():
    parada = entrenar.EarlyStopping(paciencia=2)
    assert parada.paso(0.50) is False      # mejora
    assert parada.paso(0.49) is False      # 1/2
    assert parada.paso(0.55) is False      # mejora, reinicia
    assert parada.paso(0.55) is False      # 1/2
    assert parada.paso(0.54) is True       # 2/2


def test_augment_solo_cambia_train(datos_sinteticos):
    packs, clases = cargar_conjunto(datos_sinteticos / "split_pytorch_tensors_mfcc")
    assert clases[0] == "angry" and len(clases) == 7
    sin = TensorPackDataset(packs["train"], augment=False)
    assert torch.equal(sin[0][0], packs["train"]["x"][0].float())
    con = TensorPackDataset(packs["train"], augment=True, freq_mask=3, time_mask=5)
    assert con[0][0].shape == packs["train"]["x"][0].shape


def test_error_claro_si_faltan_los_datos(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m tcoe.rutas"):
        cargar_conjunto(tmp_path / "no-existe")


# ─── Configuraciones ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("config", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_configs_completas(config):
    import yaml
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert cfg["conjunto"] in ("mdc", "mfcc")
    nombres = [r["nombre"] for r in cfg["runs"]]
    assert len(nombres) == len(set(nombres)), "nombres de run repetidos"
    for run in cfg["runs"]:
        assert {"lr", "weight_decay", "classifier_dropout", "pesos_clase"} <= run.keys()
        # El nombre debe decir lo que realmente se entrena (ver el run 2 del 4.4)
        assert run["nombre"].endswith("_cw") == run["pesos_clase"]


# ─── Entrenamiento completo, en miniatura ────────────────────────────────────

@pytest.mark.parametrize("config, conjunto", [("bigru_mfcc", "split_pytorch_tensors_mfcc"),
                                              ("bigru_mdc", "split_pytorch_tensors")])
def test_entrenamiento_de_punta_a_punta(datos_sinteticos, tmp_path, monkeypatch, config, conjunto):
    monkeypatch.setenv("TCOE_SALIDAS", str(tmp_path / "salidas"))
    resultados = entrenar.main([
        "--config", str(CONFIGS / f"{config}.yaml"),
        "--datos", str(datos_sinteticos / conjunto),
        "--runs", "run1", "--epocas", "2", "--sin-wandb", "--workers", "0",
    ])
    assert len(resultados) == 1
    r = resultados[0]
    assert r["run"].startswith("run1")
    assert 0.0 <= r["test_macro_f1"] <= 1.0
    assert r["n_test"] == 28
    assert sum(map(sum, r["matriz_confusion"])) == 28

    carpeta = tmp_path / "salidas" / config
    resumen = json.loads((carpeta / "resumen.json").read_text(encoding="utf-8"))
    assert resumen[0]["run"] == r["run"]
    assert (carpeta / f"{r['run']}_best.pth").exists()
    assert (carpeta / f"{r['run']}_confusion.png").exists()


def test_runs_inexistentes_dan_error(datos_sinteticos):
    with pytest.raises(SystemExit):
        entrenar.main(["--config", str(CONFIGS / "bigru_mfcc.yaml"), "--runs", "run99", "--sin-wandb",
                       "--datos", str(datos_sinteticos / "split_pytorch_tensors_mfcc")])
