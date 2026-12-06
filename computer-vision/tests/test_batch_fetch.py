"""Testes unitarios para download em lotes, retomada em cache e calculo de cobertura."""

from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image
from shapely.geometry import box

from sp_tennis_courts.batch_fetch import baixar_lote_blocos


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
