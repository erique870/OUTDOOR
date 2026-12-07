"""Testes unitarios offline para o verificador visual zero-shot CLIP."""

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
