"""Testes unitarios para invariantes da grade municipal (nucleo disjunto e sobreposicao)."""

from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point, Polygon

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO
from sp_tennis_courts.grid import gerar_grade_municipal


def test_gerar_grade_invariantes_nucleo_e_sobreposicao(tmp_path: Path) -> None:
    """Valida cobertura exata sem sobreposicao entre nucleos e janelas com margem."""
    # Poligono sintetico de 1.200 m x 1.200 m em EPSG:31983
    poligono = Polygon(
        [
            (325000.0, 7390000.0),
            (326200.0, 7390000.0),
            (326200.0, 7391200.0),
            (325000.0, 7391200.0),
            (325000.0, 7390000.0),
        ]
    )
    caminho_malha = tmp_path / "malha.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[poligono], crs="EPSG:31983").to_file(
        caminho_malha, driver="GPKG"
    )

    # Um ponto OSM sintetico dentro da area
    caminho_osm = tmp_path / "osm.geojson"
    gpd.GeoDataFrame(
        {"osm_id": ["node/1"]},
        geometry=[Point(325250.0, 7390250.0)],
        crs="EPSG:31983",
    ).to_crs("EPSG:4326").to_file(caminho_osm, driver="GeoJSON")

    destino_gpkg = tmp_path / "grid.gpkg"
    destino_resumo = tmp_path / "grid_summary.json"

    resumo = gerar_grade_municipal(
        caminho_malha=caminho_malha,
        caminho_osm=caminho_osm,
        destino_gpkg=destino_gpkg,
        destino_resumo=destino_resumo,
        caminho_config=CAMINHO_CONFIG_PADRAO,
    )

    grade = gpd.read_file(destino_gpkg)
    assert len(grade) == 9  # 1200x1200 dividido em blocos de 500x500 -> grade 3x3
    assert resumo["blocos_com_osm"] == 1
    assert resumo["blocos_sem_osm"] == 8
    assert abs(resumo["area_coberta_nucleos_km2"] - 1.44) < 1e-4

    # Verifica margem de 50 m em todas as direcoes e ausencia de sobreposicao entre nucleos
    for _, linha in grade.iterrows():
        assert linha["janela_minx"] == linha["nucleo_minx"] - 50.0
        assert linha["janela_maxx"] == linha["nucleo_maxx"] + 50.0
        assert linha["janela_miny"] == linha["nucleo_miny"] - 50.0
        assert linha["janela_maxy"] == linha["nucleo_maxy"] + 50.0

    # Area da uniao dos nucleos deve igualar a soma das areas individuais (disjuntos)
    assert abs(grade.geometry.union_all().area - grade.geometry.area.sum()) < 1e-6
