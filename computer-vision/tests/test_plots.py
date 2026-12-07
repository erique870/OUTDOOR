"""Testes unitarios offline para geracao reproduzivel de mapa e graficos."""

import json
from pathlib import Path

import geopandas as gpd
from PIL import Image
from shapely.geometry import Point, box

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO
from sp_tennis_courts.plots import (
    gerar_grafico_ablacao,
    gerar_grafico_distribuicao_clip,
    gerar_mapa_cobertura,
)


def test_gerar_mapa_cobertura_sintetico(tmp_path: Path) -> None:
    """Valida geracao do mapa municipal com grade, splits e OSM em PNG valido."""
    malha = tmp_path / "malha.gpkg"
    gpd.GeoDataFrame(
        [{"codigo_ibge": "3550308", "geometry": box(320000.0, 7380000.0, 340000.0, 7400000.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_file(malha, driver="GPKG")

    grade = tmp_path / "grade.gpkg"
    gpd.GeoDataFrame(
        [
            {"tile_id": "SP_1", "geometry": box(325000.0, 7385000.0, 325500.0, 7385500.0)},
            {"tile_id": "SP_2", "geometry": box(326000.0, 7385000.0, 326500.0, 7385500.0)},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_file(grade, driver="GPKG")

    cov = tmp_path / "coverage.gpkg"
    gpd.GeoDataFrame(
        [
            {"tile_id": "SP_1", "split": "dev", "status_cobertura": "em_cache", "geometry": box(325000.0, 7385000.0, 325500.0, 7385500.0)},
            {"tile_id": "SP_2", "split": "auditoria", "status_cobertura": "baixado", "geometry": box(326000.0, 7385000.0, 326500.0, 7385500.0)},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_file(cov, driver="GPKG")

    osm = tmp_path / "osm.geojson"
    gpd.GeoDataFrame(
        [{"osm_id": "node/1", "geometry": Point(325250.0, 7385250.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_crs("EPSG:4326").to_file(osm, driver="GeoJSON")

    cov_sum = tmp_path / "coverage_summary.json"
    cov_sum.write_text(
        json.dumps({"blocos_validos": 2, "area_processada_km2": 0.5, "fracao_municipio_sp": 0.001}),
        encoding="utf-8",
    )

    destino = tmp_path / "mapa.png"
    gerar_mapa_cobertura(
        caminho_malha=malha,
        caminho_grade=grade,
        caminho_coverage=cov,
        caminho_osm=osm,
        caminho_cov_summary=cov_sum,
        destino_png=destino,
        caminho_config=CAMINHO_CONFIG_PADRAO,
    )
    assert destino.exists()
    with Image.open(destino) as img:
        assert img.size == (1400, 1550)


def test_gerar_graficos_ablacao_e_clip_sinteticos(tmp_path: Path) -> None:
    """Valida geracao dos graficos de ablacao e distribuicao CLIP a partir dos JSONs."""
    ablation = tmp_path / "ablation.json"
    ablation.write_text(
        json.dumps(
            {
                "blocos_avaliados": 10,
                "variantes": {
                    "v1_alinhado_eixos": {"total_osm_recorte": 20, "total_propostas": 15, "casamentos_osm": 1, "taxa_casamento_osm": 0.05, "tempo_relogio_s": 5.0},
                    "v2_rotacionado": {"total_osm_recorte": 20, "total_propostas": 40, "casamentos_osm": 4, "taxa_casamento_osm": 0.20, "tempo_relogio_s": 8.0},
                    "v3_rotacionado_subdividido": {"total_osm_recorte": 20, "total_propostas": 80, "casamentos_osm": 8, "taxa_casamento_osm": 0.40, "tempo_relogio_s": 9.0},
                    "v4_rotacionado_subdividido_clip_aprovado": {"total_osm_recorte": 20, "total_propostas": 9, "casamentos_osm": 7, "taxa_casamento_osm": 0.35, "tempo_relogio_s": 12.0},
                },
            }
        ),
        encoding="utf-8",
    )
    dest_ab = tmp_path / "ablacao.png"
    gerar_grafico_ablacao(caminho_ablation=ablation, destino_png=dest_ab)
    assert dest_ab.exists() and dest_ab.stat().st_size > 10_000

    verifier = tmp_path / "verifier.json"
    verifier.write_text(
        json.dumps(
            {
                "total_avaliados": 100,
                "duracao_inferencia_s": 2.5,
                "por_classe_predita_clip": {
                    "telhado_ou_edificio": 70,
                    "quadra_tenis_descoberta": 15,
                    "vegetacao_ou_rua": 8,
                    "quadra_coberta": 4,
                    "outro_esporte": 3,
                },
                "visuais_por_veredicto": {"aprovado_visual": 8, "incerto_visual": 5, "rejeitado_visual": 67},
                "apenas_osm_por_veredicto": {"aprovado_visual": 12, "incerto_visual": 3, "rejeitado_visual": 5},
            }
        ),
        encoding="utf-8",
    )
    dest_clip = tmp_path / "clip.png"
    gerar_grafico_distribuicao_clip(caminho_verifier=verifier, destino_png=dest_clip)
    assert dest_clip.exists() and dest_clip.stat().st_size > 10_000
