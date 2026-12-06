"""Testes unitarios para metricas de auditoria, erro por bloco e geracao de evidencias."""

from pathlib import Path

import geopandas as gpd
from PIL import Image
from shapely.geometry import box

from sp_tennis_courts.audit import avaliar_deteccoes, gerar_evidencia_bloco


def test_avaliar_deteccoes_cancelamento_erro_por_bloco() -> None:
    """Confirma que FP e FN podem cancelar no total, mas preservam MAE > 0 por bloco."""
    bloco1 = box(0.0, 0.0, 500.0, 500.0)
    bloco2 = box(500.0, 0.0, 1000.0, 500.0)
    gdf_blocos = gpd.GeoDataFrame(
        [{"tile_id": "B1", "geometry": bloco1}, {"tile_id": "B2", "geometry": bloco2}],
        geometry="geometry",
        crs="EPSG:31983",
    )

    # 1 quadra real no B1 (omitida) e 1 alarme falso no B2
    gdf_ref = gpd.GeoDataFrame(
        [{"geometry": box(100.0, 100.0, 112.0, 124.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    )
    gdf_pred = gpd.GeoDataFrame(
        [{"geometry": box(600.0, 100.0, 612.0, 124.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    )

    metricas = avaliar_deteccoes(gdf_ref=gdf_ref, gdf_pred=gdf_pred, gdf_blocos=gdf_blocos)
    assert metricas["tp"] == 0
    assert metricas["fp"] == 1
    assert metricas["fn"] == 1
    assert metricas["precisao"] == 0.0
    assert metricas["revocacao"] == 0.0
    assert metricas["erro_assinado_medio_bloco"] == 0.0
    assert metricas["mae_por_bloco"] == 1.0


def test_gerar_evidencia_bloco_salva_png(tmp_path: Path) -> None:
    """Verifica que o gerador de evidencias cria um PNG valido com sobreposicao."""
    caminho_tile = tmp_path / "tile.png"
    Image.new("RGB", (200, 200), (100, 120, 100)).save(caminho_tile, format="PNG")

    gdf_pred = gpd.GeoDataFrame(
        [{"classe_final": "confirmada", "geometry": box(325050.0, 7390050.0, 325070.0, 7390080.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    )

    destino = tmp_path / "evidencia.png"
    gerar_evidencia_bloco(
        caminho_tile=caminho_tile,
        janela_bbox=(325000.0, 7390000.0, 325200.0, 7390200.0),
        destino_png=destino,
        gdf_pred=gdf_pred,
    )
    assert destino.exists()
    assert destino.stat().st_size > 0
