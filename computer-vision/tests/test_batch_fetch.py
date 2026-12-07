"""Testes unitarios para download em lotes, retomada em cache e calculo de cobertura."""

from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image
from shapely.geometry import box

from sp_tennis_courts.batch_fetch import baixar_lote_blocos, selecionar_blocos_alvo


def test_baixar_lote_blocos_respeita_retomada_em_cache(tmp_path: Path) -> None:
    """Garante que blocos com PNG valido em cache nao sejam baixados novamente."""
    gdf = gpd.GeoDataFrame(
        [
            {
                "tile_id": "SP_001_001",
                "janela_minx": 324950.0,
                "janela_miny": 7389950.0,
                "janela_maxx": 325550.0,
                "janela_maxy": 7390550.0,
                "area_dentro_sp_m2": 250000.0,
                "geometry": box(325000.0, 7390000.0, 325500.0, 7390500.0),
            },
            {
                "tile_id": "SP_001_002",
                "janela_minx": 324950.0,
                "janela_miny": 7390450.0,
                "janela_maxx": 325550.0,
                "janela_maxy": 7391050.0,
                "area_dentro_sp_m2": 250000.0,
                "geometry": box(325000.0, 7390500.0, 325500.0, 7391000.0),
            },
        ],
        geometry="geometry",
        crs="EPSG:31983",
    )

    dir_tiles = tmp_path / "tiles"
    dir_tiles.mkdir(parents=True, exist_ok=True)

    # Pre-popula o primeiro bloco com imagem valida para testar retomada
    arr = np.random.default_rng(7).integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    Image.fromarray(arr).save(dir_tiles / "SP_001_001.png", format="PNG")

    chamadas: list[str] = []

    def mock_baixar(bbox, largura_px, altura_px, destino: Path, srs: str):
        chamadas.append(destino.stem)
        Image.fromarray(arr).save(destino, format="PNG")
        return 0.1, 1024, True, (largura_px, altura_px)

    resumo = baixar_lote_blocos(
        gdf_blocos=gdf,
        diretorio_tiles=dir_tiles,
        destino_coverage_gpkg=tmp_path / "coverage.gpkg",
        destino_resumo=tmp_path / "coverage_summary.json",
        fn_baixar=mock_baixar,
    )

    assert chamadas == ["SP_001_002"]
    assert resumo["total_blocos_alvo"] == 2
    assert resumo["blocos_validos"] == 2
    assert resumo["por_status"] == {"em_cache": 1, "baixado": 1}
    assert abs(resumo["area_processada_km2"] - 0.5) < 1e-4


def test_selecionar_blocos_splits_e_com_osm_e_concorrencia(tmp_path: Path) -> None:
    """Garante combinacao sem duplicatas de splits + blocos com_osm e download concorrente."""
    grade = gpd.GeoDataFrame(
        [
            {"tile_id": "T_SPLIT_OSM", "tem_osm": True, "janela_minx": 0.0, "janela_miny": 0.0, "janela_maxx": 600.0, "janela_maxy": 600.0, "area_dentro_sp_m2": 250000.0, "geometry": box(50, 50, 550, 550)},
            {"tile_id": "T_SPLIT_SEM", "tem_osm": False, "janela_minx": 500.0, "janela_miny": 0.0, "janela_maxx": 1100.0, "janela_maxy": 600.0, "area_dentro_sp_m2": 250000.0, "geometry": box(550, 50, 1050, 550)},
            {"tile_id": "T_EXTRA_OSM", "tem_osm": True, "janela_minx": 1000.0, "janela_miny": 0.0, "janela_maxx": 1600.0, "janela_maxy": 600.0, "area_dentro_sp_m2": 250000.0, "geometry": box(1050, 50, 1550, 550)},
            {"tile_id": "T_FORA", "tem_osm": False, "janela_minx": 1500.0, "janela_miny": 0.0, "janela_maxx": 2100.0, "janela_maxy": 600.0, "area_dentro_sp_m2": 250000.0, "geometry": box(1550, 50, 2050, 550)},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    )
    caminho_grade = tmp_path / "sp_grid.gpkg"
    grade.to_file(caminho_grade, driver="GPKG")

    splits = grade.iloc[:2].copy()
    splits["split"] = ["dev", "auditoria"]
    splits["estrato"] = ["com_osm", "sem_osm"]
    caminho_splits = tmp_path / "splits.gpkg"
    splits.to_file(caminho_splits, driver="GPKG")

    alvo = selecionar_blocos_alvo(
        escopo="splits_e_com_osm",
        caminho_splits=caminho_splits,
        caminho_grade=caminho_grade,
    )
    assert alvo["tile_id"].tolist() == ["T_EXTRA_OSM", "T_SPLIT_OSM", "T_SPLIT_SEM"]
    mapa_split = dict(zip(alvo["tile_id"], alvo["split"]))
    assert mapa_split == {
        "T_SPLIT_OSM": "dev",
        "T_SPLIT_SEM": "auditoria",
        "T_EXTRA_OSM": "expansao_com_osm",
    }

    arr = np.random.default_rng(11).integers(0, 255, size=(32, 32, 3), dtype=np.uint8)

    def mock_baixar(bbox, largura_px, altura_px, destino: Path, srs: str):
        Image.fromarray(arr).save(destino, format="PNG")
        return 0.05, 512, True, (largura_px, altura_px)

    resumo = baixar_lote_blocos(
        gdf_blocos=alvo,
        diretorio_tiles=tmp_path / "tiles",
        destino_coverage_gpkg=tmp_path / "coverage.gpkg",
        destino_resumo=tmp_path / "coverage_summary.json",
        fn_baixar=mock_baixar,
        max_workers=2,
    )
    assert resumo["total_blocos_alvo"] == 3
    assert resumo["blocos_validos"] == 3
    assert resumo["por_status"] == {"baixado": 3}
