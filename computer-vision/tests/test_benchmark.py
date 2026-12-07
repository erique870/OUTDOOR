"""Testes unitarios offline para benchmark de concordancia OSM e ablacao."""

import json
import math
from pathlib import Path

import geopandas as gpd
from PIL import Image, ImageDraw
from shapely.geometry import box

from sp_tennis_courts.benchmark import avaliar_contra_osm, executar_benchmark_ablacao
from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO


def test_avaliar_contra_osm() -> None:
    """Valida contagem 1-a-1 de casamentos, omissoes e propostas fora do OSM."""
    q1 = box(325100.0, 7390100.0, 325112.0, 7390124.0)
    q2 = box(325200.0, 7390100.0, 325212.0, 7390124.0)
    q_extra = box(325300.0, 7390100.0, 325312.0, 7390124.0)

    gdf_osm = gpd.GeoDataFrame([{"geometry": q1}, {"geometry": q2}], geometry="geometry", crs="EPSG:31983")
    gdf_pred = gpd.GeoDataFrame([{"geometry": q1}, {"geometry": q_extra}], geometry="geometry", crs="EPSG:31983")

    res = avaliar_contra_osm(gdf_osm, gdf_pred)
    assert res["total_osm_recorte"] == 2
    assert res["total_propostas"] == 2
    assert res["casamentos_osm"] == 1
    assert res["omissoes_sobre_osm"] == 1
    assert res["propostas_fora_osm"] == 1
    assert res["taxa_casamento_osm"] == 0.5


def test_executar_benchmark_ablacao_detecta_ganho_rotacionado(tmp_path: Path) -> None:
    """Confirma em imagem sintetica que v2 rotacionado encontra quadra inclinada perdida por v1."""
    img = Image.new("RGB", (1200, 1200), (140, 140, 140))
    desenho = ImageDraw.Draw(img)

    cx, cy = 600.0, 600.0
    ang = math.radians(45.0)
    cos_a, sin_a = math.cos(ang), math.sin(ang)

    def _rot(dx: float, dy: float) -> tuple[float, float]:
        return (cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a)

    desenho.polygon([_rot(-36, -18), _rot(36, -18), _rot(36, 18), _rot(-36, 18)], fill=(40, 140, 60))
    linhas = [_rot(-28, -12), _rot(28, -12), _rot(28, 12), _rot(-28, 12)]
    desenho.polygon(linhas + [linhas[0]], outline=(245, 245, 245), width=2)

    caminho_tile = tmp_path / "SP_001_001.png"
    img.save(caminho_tile, format="PNG")

    caminho_cov = tmp_path / "coverage.gpkg"
    gpd.GeoDataFrame(
        [
            {
                "tile_id": "SP_001_001",
                "status_cobertura": "em_cache",
                "arquivo_tile": str(caminho_tile),
                "janela_minx": 324950.0,
                "janela_miny": 7389950.0,
                "janela_maxx": 325550.0,
                "janela_maxy": 7390550.0,
                "nucleo_minx": 325000.0,
                "nucleo_miny": 7390000.0,
                "nucleo_maxx": 325500.0,
                "nucleo_maxy": 7390500.0,
                "geometry": box(325000.0, 7390000.0, 325500.0, 7390500.0),
            }
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_file(caminho_cov, driver="GPKG")

    # Quadra OSM exatamente no centro do bloco
    caminho_osm = tmp_path / "osm.geojson"
    gpd.GeoDataFrame(
        [{"osm_id": "way/1", "status_cobertura": "cobertura_desconhecida", "geometry": box(325238.0, 7390238.0, 325262.0, 7390262.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_crs("EPSG:4326").to_file(caminho_osm, driver="GeoJSON")

    destino_ab = tmp_path / "ablation.json"
    resumo = executar_benchmark_ablacao(
        caminho_coverage=caminho_cov,
        caminho_osm=caminho_osm,
        caminho_verificado_clip=tmp_path / "nao_existe.gpkg",
        caminho_verifier_summary=tmp_path / "nao_existe.json",
        destino_ablation=destino_ab,
        caminho_config=CAMINHO_CONFIG_PADRAO,
    )

    assert destino_ab.exists()
    dados = json.loads(destino_ab.read_text(encoding="utf-8"))
    v1 = dados["variantes"]["v1_alinhado_eixos"]
    v2 = dados["variantes"]["v2_rotacionado"]
    v3 = dados["variantes"]["v3_rotacionado_subdividido"]
    assert v1["casamentos_osm"] == 0
    assert v2["casamentos_osm"] == 1
    assert v3["casamentos_osm"] == 1


def test_benchmark_ablacao_mede_ganho_subdivisao_contiguas(tmp_path: Path) -> None:
    """Confirma que v3 (subdivisao de clusters) recupera quadras contiguas perdidas por v2."""
    img = Image.new("RGB", (1200, 1200), (140, 140, 140))
    desenho = ImageDraw.Draw(img)

    # Clube com 2 quadras contiguas (36 m x 36 m = 72 px x 72 px a 0.5 m/px)
    x0, y0 = 564, 564
    desenho.rectangle([x0, y0, x0 + 72, y0 + 72], fill=(185, 85, 50))
    for dy in (0, 36):
        desenho.rectangle([x0 + 8, y0 + dy + 6, x0 + 64, y0 + dy + 30], outline=(245, 245, 245), width=2)
        desenho.line([x0 + 36, y0 + dy + 6, x0 + 36, y0 + dy + 30], fill=(245, 245, 245), width=2)

    caminho_tile = tmp_path / "SP_001_001.png"
    img.save(caminho_tile, format="PNG")

    caminho_cov = tmp_path / "coverage.gpkg"
    gpd.GeoDataFrame(
        [
            {
                "tile_id": "SP_001_001",
                "status_cobertura": "em_cache",
                "arquivo_tile": str(caminho_tile),
                "janela_minx": 324950.0,
                "janela_miny": 7389950.0,
                "janela_maxx": 325550.0,
                "janela_maxy": 7390550.0,
                "nucleo_minx": 325000.0,
                "nucleo_miny": 7390000.0,
                "nucleo_maxx": 325500.0,
                "nucleo_maxy": 7390500.0,
                "geometry": box(325000.0, 7390000.0, 325500.0, 7390500.0),
            }
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_file(caminho_cov, driver="GPKG")

    # Duas quadras OSM contiguas correspondentes
    caminho_osm = tmp_path / "osm.geojson"
    gpd.GeoDataFrame(
        [
            {"osm_id": "way/1", "status_cobertura": "cobertura_desconhecida", "geometry": box(325232.0, 7390250.0, 325268.0, 7390268.0)},
            {"osm_id": "way/2", "status_cobertura": "cobertura_desconhecida", "geometry": box(325232.0, 7390232.0, 325268.0, 7390250.0)},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_crs("EPSG:4326").to_file(caminho_osm, driver="GeoJSON")

    destino_ab = tmp_path / "ablation.json"
    executar_benchmark_ablacao(
        caminho_coverage=caminho_cov,
        caminho_osm=caminho_osm,
        caminho_verificado_clip=tmp_path / "nao_existe.gpkg",
        caminho_verifier_summary=tmp_path / "nao_existe.json",
        destino_ablation=destino_ab,
        caminho_config=CAMINHO_CONFIG_PADRAO,
    )

    dados = json.loads(destino_ab.read_text(encoding="utf-8"))
    v2 = dados["variantes"]["v2_rotacionado"]
    v3 = dados["variantes"]["v3_rotacionado_subdividido"]
    assert v2["casamentos_osm"] == 0
    assert v3["casamentos_osm"] == 2
