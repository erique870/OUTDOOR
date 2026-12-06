"""Testes unitarios para processamento da malha municipal e manifesto."""

import json
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Polygon

from sp_tennis_courts.boundary import calcular_sha256, processar_malha_municipal
from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO


def test_processar_malha_municipal_reprojeta_e_gera_manifesto(tmp_path: Path) -> None:
    """Valida reprojecao para EPSG:31983, calculo de area e registro no manifesto."""
    # Poligono sintetico de ~0.01 x 0.01 grau na regiao de Sao Paulo
    poligono = Polygon(
        [
            (-46.65, -23.56),
            (-46.64, -23.56),
            (-46.64, -23.55),
            (-46.65, -23.55),
            (-46.65, -23.56),
        ]
    )
    raw_geojson = tmp_path / "sp_raw.geojson"
    gpd.GeoDataFrame({"id": [1]}, geometry=[poligono], crs="EPSG:4326").to_file(
        raw_geojson, driver="GeoJSON"
    )

    destino_gpkg = tmp_path / "sp_31983.gpkg"
    manifesto = tmp_path / "manifest.json"

    registro = processar_malha_municipal(
        caminho_raw=raw_geojson,
        destino_gpkg=destino_gpkg,
        caminho_config=CAMINHO_CONFIG_PADRAO,
        caminho_manifesto=manifesto,
    )

    assert destino_gpkg.exists()
    assert manifesto.exists()
    assert registro["crs_trabalho"] == "EPSG:31983"
    assert registro["area_km2"] > 0
    assert registro["sha256_raw"] == calcular_sha256(raw_geojson)

    dados_manifesto = json.loads(manifesto.read_text(encoding="utf-8"))
    assert "malha_municipal" in dados_manifesto

    gdf_lido = gpd.read_file(destino_gpkg)
    assert str(gdf_lido.crs) == "EPSG:31983"
