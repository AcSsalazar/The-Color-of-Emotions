import pytest
import torch

from tcoe.modelo import EmotionCGRU


@pytest.mark.parametrize("alto, gru_input", [(13, 192), (60, 960)])
def test_salida_para_mfcc_y_mel(alto, gru_input):
    modelo = EmotionCGRU(num_classes=7, alto_entrada=alto).eval()
    assert modelo.gru_input_size == gru_input
    with torch.no_grad():
        salida = modelo(torch.randn(4, 3, alto, 51))
    assert salida.shape == (4, 7)
    assert torch.isfinite(salida).all()


def test_funciona_con_otra_duracion():
    """El pooling temporal promedio permite cambiar el número de frames."""
    modelo = EmotionCGRU(num_classes=7, alto_entrada=13).eval()
    with torch.no_grad():
        assert modelo(torch.randn(2, 3, 13, 120)).shape == (2, 7)


def test_numero_de_parametros_del_notebook_4_4():
    """La versión MFCC debe tener la misma arquitectura que el notebook 4.4."""
    modelo = EmotionCGRU(num_classes=7, alto_entrada=13)
    assert sum(p.numel() for p in modelo.parameters()) == 206_215
