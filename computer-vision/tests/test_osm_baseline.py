"""Testes unitarios para extracao e classificacao da linha de base OSM."""

import json
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Polygon

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO
from sp_tennis_courts.osm_baseline import (
    classificar_cobertura_osm,
    processar_resposta_overpass,
)


def test_classificar_cobertura_osm() -> None:
    """Verifica a classificacao das tags de cobertura conforme regras operacionais."""
    assert classificar_cobertura_osm({"covered": "yes"}) == "coberta_excluida"
    assert classificar_cobertura_osm({"indoor": "yes"}) == "coberta_excluida"
    assert classificar_cobertura_osm({"roof": "yes"}) == "coberta_excluida"
    assert classificar_cobertura_osm({"covered": "no"}) == "descoberta_provavel"
    assert classificar_cobertura_osm({"sport": "tennis"}) == "cobertura_desconhecida"


def test_processar_resposta_overpass_filtra_por_centroide(tmp_path: Path) -> None:
    """Garante filtragem espacial por centroide e contabilizacao correta no resumo."""
    malha_poligono = Polygon(
        [
            (-46.66, -23.57),
            (-46.63, -23.57),
            (-46.63, -23.54),
            (-46.66, -23.54),
            (-46.66, -23.57),
        ]
    )
    caminho_malha = tmp_path / "malha.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[malha_poligono], crs="EPSG:4326").to_crs(
        "EPSG:31983"
    ).to_file(caminho_malha, driver="GPKG")

    overpass_sintetico = {
        "elements": [
            {
                "type": "way",
                "id": 101,
                "tags": {"leisure": "pitch", "sport": "tennis", "covered": "no"},
                "geometry": [
                    {"lon": -46.6500, "lat": -23.5500},
                    {"lon": -46.6498, "lat": -23.5500},
                    {"lon": -46.6498, "lat": -23.5502},
                    {"lon": -46.6500, "lat": -23.5502},
                    {"lon": -46.6500, "lat": -23.5500},
                ],
            },
            {
                "type": "node",
                "id": 102,
                "lon": -46.645,
                "lat": -23.555,
                "tags": {"leisure": "pitch", "sport": "tennis", "indoor": "yes"},
            },
            {
                "type": "node",
                "id": 103,
                "lon": -46.700,  # Fora do poligono sintetico
                "lat": -23.600,
                "tags": {"leisure": "pitch", "sport": "tennis"},
            },
        ]
    }
    caminho_raw = tmp_path / "osm_raw.json"
    caminho_raw.write_text(json.dumps(overpass_sintetico), encoding="utf-8")

    destino_geojson = tmp_path / "osm.geojson"
    destino_resumo = tmp_path / "resumo.json"
    manifesto = tmp_path / "manifest.json"

    resumo = processar_resposta_overpass(
        caminho_raw=caminho_raw,
        caminho_malha=caminho_malha,
        destino_geojson=destino_geojson,
        destino_resumo=destino_resumo,
        caminho_config=CAMINHO_CONFIG_PADRAO,
        caminho_manifesto=manifesto,
    )

    assert destino_geojson.exists()
    assert destino_resumo.exists()
    assert resumo["total_elementos_bbox"] == 3
    assert resumo["total_dentro_sp"] == 2
    assert resumo["por_status_cobertura"]["descoberta_provavel"] == 1
    assert resumo["por_status_cobertura"]["coberta_excluida"] == 1
