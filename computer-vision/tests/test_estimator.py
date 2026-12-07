"""Testes unitarios offline para o estimador estratificado municipal."""

import json
import math
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO
from sp_tennis_courts.estimator import (
    calcular_estimativa_estratificada,
    gerar_estimativa_municipal,
)


def test_calcular_estimativa_estratificada_formula_exata_com_fpc() -> None:
    """Valida total Horvitz-Thompson, variancia com FPC e determinismo do bootstrap."""
    contagens = {
        "com_osm": [2, 4, 2, 4],  # media=3.0, s^2=4/3
        "sem_osm": [0, 0, 2, 0],  # media=0.5, s^2=1.0
    }
    universo = {"com_osm": 100, "sem_osm": 1000}

    res = calcular_estimativa_estratificada(
        contagens_por_estrato=contagens,
        tamanhos_universo=universo,
        n_bootstrap=1000,
        semente=42,
        total_confirmado_observado=14,
    )

    # Total esperado = 100*3.0 + 1000*0.5 = 800.0
    assert res["total_estimado_municipal"] == 800.0

    var_h1 = (100.0**2) * (1.0 - 4.0 / 100.0) * ((4.0 / 3.0) / 4.0)
    var_h2 = (1000.0**2) * (1.0 - 4.0 / 1000.0) * (1.0 / 4.0)
    ep_esperado = round(math.sqrt(var_h1 + var_h2), 2)
    assert res["erro_padrao"] == ep_esperado
    assert res["ic95_analitico"][0] >= 14.0
    assert res["ic95_analitico"][1] > res["total_estimado_municipal"]
    assert res["ic95_bootstrap"][0] <= res["total_estimado_municipal"] <= res["ic95_bootstrap"][1]


def test_calcular_estimativa_censo_completo_tem_erro_zero() -> None:
    """Quando toda a populacao foi auditada (n_h == N_h), FPC zera o erro padrao."""
    res = calcular_estimativa_estratificada(
        contagens_por_estrato={"com_osm": [1, 3], "sem_osm": [0, 2]},
        tamanhos_universo={"com_osm": 2, "sem_osm": 2},
        n_bootstrap=500,
        semente=42,
    )
    assert res["total_estimado_municipal"] == 6.0
    assert res["erro_padrao"] == 0.0
    assert res["ic95_analitico"] == [6.0, 6.0]
    assert res["ic95_bootstrap"] == [6.0, 6.0]


def test_gerar_estimativa_municipal_sem_e_com_referencia(tmp_path: Path) -> None:
    """Valida estado aguardando_referencia_anotada e estimativa_auditada sobre GeoPackages."""
    linhas_grade = []
    for i in range(4):
        tem_osm = i < 2
        linhas_grade.append(
            {
                "tile_id": f"B_{i}",
                "tem_osm": tem_osm,
                "estrato": "com_osm" if tem_osm else "sem_osm",
                "split": "auditoria",
                "geometry": box(i * 500.0, 0.0, (i + 1) * 500.0, 500.0),
            }
        )
    # Adiciona 6 blocos nao sorteados (3 com_osm, 3 sem_osm)
    for i in range(4, 10):
        tem_osm = i < 7
        linhas_grade.append(
            {
                "tile_id": f"B_{i}",
                "tem_osm": tem_osm,
                "estrato": "com_osm" if tem_osm else "sem_osm",
                "split": "nao_sorteado",
                "geometry": box(i * 500.0, 0.0, (i + 1) * 500.0, 500.0),
            }
        )

    gdf_grade = gpd.GeoDataFrame(linhas_grade, geometry="geometry", crs="EPSG:31983")
    caminho_grade = tmp_path / "sp_grid.gpkg"
    gdf_grade.to_file(caminho_grade, driver="GPKG")

    caminho_splits = tmp_path / "splits.gpkg"
    gdf_grade[gdf_grade["split"] == "auditoria"].to_file(caminho_splits, driver="GPKG")

    caminho_courts = tmp_path / "courts.geojson"
    gpd.GeoDataFrame(
        [{"court_id": "Q1", "classe_final": "confirmada", "geometry": box(100.0, 100.0, 112.0, 124.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_crs("EPSG:4326").to_file(caminho_courts, driver="GeoJSON")

    destino_json = tmp_path / "municipal_estimate.json"
    caminho_ref = tmp_path / "referencia_auditoria.gpkg"

    # 1) Sem referencia anotada
    res_sem = gerar_estimativa_municipal(
        caminho_grade=caminho_grade,
        caminho_splits=caminho_splits,
        caminho_referencia=caminho_ref,
        caminho_courts=caminho_courts,
        destino_json=destino_json,
        caminho_config=CAMINHO_CONFIG_PADRAO,
    )
    assert res_sem["status"] == "aguardando_referencia_anotada"
    assert res_sem["universo_estratos"] == {"com_osm": 5, "sem_osm": 5, "total_blocos": 10}
    assert res_sem["inventario_observado_classes"] == {"confirmada": 1}

    # 2) Com referencia anotada: 2 quadras em B_0 (com_osm), 0 em B_1 (com_osm), 1 em B_2 (sem_osm), 0 em B_3
    gpd.GeoDataFrame(
        [
            {"geometry": box(50.0, 50.0, 62.0, 74.0)},
            {"geometry": box(100.0, 100.0, 112.0, 124.0)},
            {"geometry": box(1100.0, 100.0, 1112.0, 124.0)},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_file(caminho_ref, driver="GPKG")

    res_com = gerar_estimativa_municipal(
        caminho_grade=caminho_grade,
        caminho_splits=caminho_splits,
        caminho_referencia=caminho_ref,
        caminho_courts=caminho_courts,
        destino_json=destino_json,
        caminho_config=CAMINHO_CONFIG_PADRAO,
        n_bootstrap=500,
    )
    assert res_com["status"] == "estimativa_auditada"
    est = res_com["estimativa_estratificada"]
    # com_osm: N=5, media=1.0 -> 5.0; sem_osm: N=5, media=0.5 -> 2.5 => Total = 7.5
    assert est["total_estimado_municipal"] == 7.5
    salvo = json.loads(destino_json.read_text(encoding="utf-8"))
    assert salvo["status"] == "estimativa_auditada"
