from pathlib import Path

import pytest

from tcoe import rutas


def test_plataforma_forzada(monkeypatch):
    monkeypatch.setenv("TCOE_PLATAFORMA", "camber")
    assert rutas.plataforma() == "camber"


def test_plataforma_forzada_invalida(monkeypatch):
    monkeypatch.setenv("TCOE_PLATAFORMA", "laptop-del-vecino")
    with pytest.raises(ValueError, match="no es válida"):
        rutas.plataforma()


@pytest.mark.parametrize("nombre", rutas.PLATAFORMAS)
def test_todas_las_plataformas_tienen_rutas(monkeypatch, nombre):
    monkeypatch.setenv("TCOE_PLATAFORMA", nombre)
    assert isinstance(rutas.carpeta_datos(), Path)
    assert isinstance(rutas.carpeta_salidas(crear=False), Path)


def test_rutas_relativas_se_resuelven_desde_el_repo(monkeypatch):
    monkeypatch.setenv("TCOE_PLATAFORMA", "local")
    assert rutas.carpeta_datos() == rutas.RAIZ_REPO / "data"


def test_variables_de_entorno_sobrescriben_el_yaml(monkeypatch, tmp_path):
    monkeypatch.setenv("TCOE_DATOS", str(tmp_path / "mis-datos"))
    monkeypatch.setenv("TCOE_SALIDAS", str(tmp_path / "mis-salidas"))
    assert rutas.carpeta_datos() == tmp_path / "mis-datos"
    salidas = rutas.carpeta_salidas()
    assert salidas == tmp_path / "mis-salidas" and salidas.is_dir()


def test_carpeta_conjunto(monkeypatch, tmp_path):
    monkeypatch.setenv("TCOE_DATOS", str(tmp_path))
    assert rutas.carpeta_conjunto("mfcc") == tmp_path / "split_pytorch_tensors_mfcc"
    assert rutas.carpeta_conjunto("mdc") == tmp_path / "split_pytorch_tensors"
    with pytest.raises(KeyError):
        rutas.carpeta_conjunto("espectrograma-imaginario")
