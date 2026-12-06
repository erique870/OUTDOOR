"""Testes unitarios para separacao espacial e estratificacao dos splits."""

from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from sp_tennis_courts.splits import gerar_splits_geograficos, verificar_vazamento_espacial


def test_gerar_splits_sem_vazamento_espacial(tmp_path: Path) -> None:
    """Garante zero vizinhanca entre dev e auditoria e presenca dos dois estratos."""
    linhas = []
    for col in range(6):
        for row in range(6):
            tem_osm = (col + row) % 2 == 0
            linhas.append(
                {
                    "tile_id": f"SP_{col:03d}_{row:03d}",
                    "col": col,
                    "row": row,
                    "tem_osm": tem_osm,
                    "qtd_osm": 1 if tem_osm else 0,
                    "geometry": box(col * 500.0, row * 500.0, (col + 1) * 500.0, (row + 1) * 500.0),
                }
            )

    caminho_grade = tmp_path / "grid.gpkg"
    gpd.GeoDataFrame(linhas, geometry="geometry", crs="EPSG:31983").to_file(
        caminho_grade, driver="GPKG"
    )

    destino_gpkg = tmp_path / "splits.gpkg"
    destino_resumo = tmp_path / "splits_summary.json"

    resumo = gerar_splits_geograficos(
        caminho_grade=caminho_grade,
        destino_gpkg=destino_gpkg,
        destino_resumo=destino_resumo,
        n_dev_com_osm=3,
        n_dev_sem_osm=3,
        n_aud_com_osm=3,
        n_aud_sem_osm=3,
        semente=42,
    )

    splits = gpd.read_file(destino_gpkg)
    assert len(splits) == 12
    assert resumo["vazamento_espacial_vizinhos"] == 0
    assert verificar_vazamento_espacial(splits) == 0
    assert resumo["amostra"] == {
        "dev_com_osm": 3,
        "dev_sem_osm": 3,
        "auditoria_com_osm": 3,
        "auditoria_sem_osm": 3,
    }
