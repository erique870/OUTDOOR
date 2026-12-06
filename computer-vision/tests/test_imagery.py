"""Testes unitarios para calculo de janela, montagem de requisicao WMS e validacao de imagem."""

import io

import numpy as np
from PIL import Image

from sp_tennis_courts.imagery import (
    calcular_bbox_e_dimensoes,
    montar_parametros_wms,
    validar_imagem_bytes,
)


def test_calcular_bbox_e_dimensoes() -> None:
    """Verifica bounding box centrada e dimensoes em pixels para 0.25 m/px."""
    bbox, largura, altura = calcular_bbox_e_dimensoes(
        centro_x=330000.0,
        centro_y=7390000.0,
        tamanho_lado_m=250.0,
        resolucao_m_px=0.25,
    )
    assert bbox == (329875.0, 7389875.0, 330125.0, 7390125.0)
    assert largura == 1000
    assert altura == 1000


def test_montar_parametros_wms() -> None:
    """Garante parametros corretos para WMS 1.1.1 em EPSG:31983."""
    params = montar_parametros_wms(
        bbox=(329875.0, 7389875.0, 330125.0, 7390125.0),
        largura_px=1000,
        altura_px=1000,
    )
    assert params["VERSION"] == "1.1.1"
    assert params["SRS"] == "EPSG:31983"
    assert params["WIDTH"] == "1000"
    assert params["HEIGHT"] == "1000"
    assert "geoportal:ORTO_RGB_2020" in params["LAYERS"]


def test_validar_imagem_bytes() -> None:
    """Distingue imagem RGB com textura de imagem uniforme ou invalida."""
    arr = np.random.default_rng(42).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")

    valida, tamanho, desvio = validar_imagem_bytes(buf.getvalue())
    assert valida is True
    assert tamanho == (64, 64)
    assert desvio > 1.0

    # Imagem totalmente branca nao deve ser aceita como valida
    branca = np.full((64, 64, 3), 255, dtype=np.uint8)
    buf_branca = io.BytesIO()
    Image.fromarray(branca).save(buf_branca, format="PNG")
    valida_branca, _, _ = validar_imagem_bytes(buf_branca.getvalue())
    assert valida_branca is False
