"""Testes unitarios offline para o verificador visual zero-shot CLIP."""

import csv
import json
from pathlib import Path

import geopandas as gpd
from PIL import Image
from shapely.geometry import box

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO
from sp_tennis_courts.verifier import (
    decidir_veredicto_clip,
    extrair_recorte_candidato,
    verificar_candidatos,
)


def test_decidir_veredicto_clip() -> None:
    """Verifica regras de decisao para aprovado, rejeitado e incerto."""
    ver_ok, cls_ok, _ = decidir_veredicto_clip(
        {"quadra_tenis_descoberta": 0.65, "telhado_ou_edificio": 0.20, "outro_esporte": 0.15}
    )
    assert ver_ok == "aprovado_visual"
    assert cls_ok == "quadra_tenis_descoberta"

    ver_rej, cls_rej, _ = decidir_veredicto_clip(
        {"quadra_tenis_descoberta": 0.10, "telhado_ou_edificio": 0.75, "outro_esporte": 0.15}
    )
    assert ver_rej == "rejeitado_visual"
    assert cls_rej == "telhado_ou_edificio"

    ver_inc, _, _ = decidir_veredicto_clip(
        {"quadra_tenis_descoberta": 0.35, "outro_esporte": 0.40, "telhado_ou_edificio": 0.25}
    )
    assert ver_inc == "incerto_visual"


def test_extrair_recorte_e_verificar_candidatos_mock(tmp_path: Path) -> None:
    """Valida extracao de recorte e pipeline de verificacao usando classificador mockado."""
    tile = tmp_path / "SP_001_001.png"
    Image.new("RGB", (400, 400), (100, 140, 100)).save(tile, format="PNG")

    jbox = (325000.0, 7390000.0, 325600.0, 7390600.0)
    geom_q1 = box(325100.0, 7390100.0, 325120.0, 7390140.0)
    geom_q2 = box(325300.0, 7390300.0, 325320.0, 7390340.0)

    recorte = extrair_recorte_candidato(geom_q1, tile, jbox, margem_m=6.0)
    assert recorte.size[0] > 0 and recorte.size[1] > 0

    caminho_cov = tmp_path / "coverage.gpkg"
    gpd.GeoDataFrame(
        [
            {
                "tile_id": "SP_001_001",
                "status_cobertura": "em_cache",
                "arquivo_tile": str(tile),
                "janela_minx": jbox[0],
                "janela_miny": jbox[1],
                "janela_maxx": jbox[2],
                "janela_maxy": jbox[3],
                "geometry": box(325050.0, 7390050.0, 325550.0, 7390550.0),
            }
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_file(caminho_cov, driver="GPKG")

    caminho_courts = tmp_path / "courts.geojson"
    gpd.GeoDataFrame(
        [
            {"court_id": "SP_Q_1", "origem": "apenas_visual", "geometry": geom_q1},
            {"court_id": "SP_Q_2", "origem": "apenas_osm", "geometry": geom_q2},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_crs("EPSG:4326").to_file(caminho_courts, driver="GeoJSON")

    def mock_pontuar(imagens: list[Image.Image]) -> list[dict[str, float]]:
        return [
            {"quadra_tenis_descoberta": 0.72, "telhado_ou_edificio": 0.28},
            {"quadra_tenis_descoberta": 0.08, "quadra_coberta": 0.92},
        ][: len(imagens)]

    resumo = verificar_candidatos(
        caminho_courts=caminho_courts,
        caminho_coverage=caminho_cov,
        destino_gpkg=tmp_path / "verif.gpkg",
        destino_resumo=tmp_path / "verifier_summary.json",
        caminho_config=CAMINHO_CONFIG_PADRAO,
        caminho_manifesto=tmp_path / "manifest.json",
        fn_pontuar=mock_pontuar,
    )

    assert resumo["total_avaliados"] == 2
    assert resumo["por_veredicto_clip"] == {"aprovado_visual": 1, "rejeitado_visual": 1}
    assert resumo["visuais_por_veredicto"] == {"aprovado_visual": 1}
    assert resumo["apenas_osm_por_veredicto"] == {"rejeitado_visual": 1}


def test_verificar_candidatos_integra_courts_reviews_e_preserva_humano(tmp_path: Path) -> None:
    """Garante atualizacao de courts.geojson, filtragem de reviews.csv e preservacao humana."""
    tile = tmp_path / "SP_001_001.png"
    Image.new("RGB", (400, 400), (100, 140, 100)).save(tile, format="PNG")

    jbox = (325000.0, 7390000.0, 325600.0, 7390600.0)
    geom_q1 = box(325100.0, 7390100.0, 325120.0, 7390140.0)
    geom_q2 = box(325200.0, 7390200.0, 325220.0, 7390240.0)
    geom_q3 = box(325300.0, 7390300.0, 325320.0, 7390340.0)

    caminho_cov = tmp_path / "coverage.gpkg"
    gpd.GeoDataFrame(
        [
            {
                "tile_id": "SP_001_001",
                "status_cobertura": "em_cache",
                "arquivo_tile": str(tile),
                "janela_minx": jbox[0],
                "janela_miny": jbox[1],
                "janela_maxx": jbox[2],
                "janela_maxy": jbox[3],
                "geometry": box(325050.0, 7390050.0, 325550.0, 7390550.0),
            }
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_file(caminho_cov, driver="GPKG")

    caminho_courts = tmp_path / "courts.geojson"
    gpd.GeoDataFrame(
        [
            {
                "court_id": "SP_Q_1",
                "origem": "apenas_visual",
                "classe_inicial": "candidata",
                "classe_final": "candidata",
                "motivo": "deteccao_visual_nao_revisada",
                "tile_id": "SP_001_001",
                "osm_id": "",
                "confianca": 0.80,
                "geometry": geom_q1,
            },
            {
                "court_id": "SP_Q_2",
                "origem": "apenas_visual",
                "classe_inicial": "candidata",
                "classe_final": "candidata",
                "motivo": "deteccao_visual_nao_revisada",
                "tile_id": "SP_001_001",
                "osm_id": "",
                "confianca": 0.72,
                "geometry": geom_q2,
            },
            {
                "court_id": "SP_Q_3",
                "origem": "apenas_visual",
                "classe_inicial": "candidata",
                "classe_final": "confirmada",
                "motivo": "revisao_manual",
                "tile_id": "SP_001_001",
                "osm_id": "",
                "confianca": 0.68,
                "geometry": geom_q3,
            },
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_crs("EPSG:4326").to_file(caminho_courts, driver="GeoJSON")

    caminho_reviews = tmp_path / "reviews.csv"
    caminho_reviews.write_text(
        "court_id,origem,classe_inicial,classe_revisada,motivo_revisao,tile_id,osm_id,confianca\n"
        "SP_Q_3,apenas_visual,candidata,confirmada,revisao_manual,SP_001_001,,0.68\n",
        encoding="utf-8",
    )

    caminho_inv_sum = tmp_path / "inventory_summary.json"
    caminho_inv_sum.write_text(
        json.dumps({"total_inventario": 3, "por_classe_final": {"candidata": 2, "confirmada": 1}}),
        encoding="utf-8",
    )

    # q1 aprovado, q2 rejeitado (telhado), q3 rejeitado pelo CLIP mas protegido por revisao humana
    def mock_pontuar(imagens: list[Image.Image]) -> list[dict[str, float]]:
        return [
            {"quadra_tenis_descoberta": 0.78, "telhado_ou_edificio": 0.22},
            {"quadra_tenis_descoberta": 0.05, "telhado_ou_edificio": 0.95},
            {"quadra_tenis_descoberta": 0.12, "telhado_ou_edificio": 0.88},
        ][: len(imagens)]

    verificar_candidatos(
        caminho_courts=caminho_courts,
        caminho_coverage=caminho_cov,
        destino_gpkg=tmp_path / "verif.gpkg",
        destino_resumo=tmp_path / "verifier_summary.json",
        caminho_config=CAMINHO_CONFIG_PADRAO,
        caminho_manifesto=tmp_path / "manifest.json",
        fn_pontuar=mock_pontuar,
        atualizar_courts=True,
        caminho_reviews=caminho_reviews,
        caminho_inventory_summary=caminho_inv_sum,
    )

    gdf_atualizado = gpd.read_file(caminho_courts).set_index("court_id")
    assert gdf_atualizado.loc["SP_Q_1", "classe_final"] == "candidata"
    assert gdf_atualizado.loc["SP_Q_1", "veredicto_clip"] == "aprovado_visual"
    assert gdf_atualizado.loc["SP_Q_2", "classe_final"] == "excluida"
    assert gdf_atualizado.loc["SP_Q_2", "veredicto_clip"] == "rejeitado_visual"
    # Revisao humana em SP_Q_3 nao pode ser sobrescrita pelo CLIP
    assert gdf_atualizado.loc["SP_Q_3", "classe_final"] == "confirmada"
    assert gdf_atualizado.loc["SP_Q_3", "motivo"] == "revisao_manual"

    # reviews.csv deve manter SP_Q_1 e SP_Q_3 (revisada), removendo SP_Q_2 (excluida pelo CLIP)
    with caminho_reviews.open("r", encoding="utf-8", newline="") as f:
        linhas_rev = list(csv.DictReader(f))
    ids_rev = [row["court_id"] for row in linhas_rev]
    assert "SP_Q_1" in ids_rev
    assert "SP_Q_3" in ids_rev
    assert "SP_Q_2" not in ids_rev

    inv_sum = json.loads(caminho_inv_sum.read_text(encoding="utf-8"))
    assert inv_sum["verificacao_clip_aplicada"] is True
    assert inv_sum["por_classe_final"] == {"candidata": 1, "excluida": 1, "confirmada": 1}
