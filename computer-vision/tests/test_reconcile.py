"""Testes unitarios para conciliacao OSM + visual e deduplicacao espacial."""

from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from sp_tennis_courts.reconcile import conciliar_e_deduplicar


def test_deduplicacao_clube_duas_quadras_contiguas_com_repeticao(tmp_path: Path) -> None:
    """Caso do enunciado: 2 quadras lado a lado + 1 repeticao em bloco vizinho -> 2 IDs."""
    quadra_a = box(325000.0, 7390000.0, 325011.0, 7390024.0)
    # Quadra B ao lado (centro distante ~14 m da Quadra A)
    quadra_b = box(325014.0, 7390000.0, 325025.0, 7390024.0)
    # Repeticao da Quadra A com pequeno deslocamento (2 m) vinda de bloco sobreposto
    quadra_a_dup = box(325001.5, 7390001.0, 325012.5, 7390025.0)

    gdf_visual = gpd.GeoDataFrame(
        [
            {"tile_id": "SP_001_001", "confianca": 0.90, "geometry": quadra_a},
            {"tile_id": "SP_001_001", "confianca": 0.88, "geometry": quadra_b},
            {"tile_id": "SP_002_001", "confianca": 0.72, "geometry": quadra_a_dup},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    )
    gdf_osm = gpd.GeoDataFrame(
        columns=["osm_id", "status_cobertura", "geometry"],
        geometry="geometry",
        crs="EPSG:31983",
    )

    gdf_inv, resumo = conciliar_e_deduplicar(
        gdf_visual=gdf_visual,
        gdf_osm=gdf_osm,
        iou_minimo=0.30,
        dist_max_centroide_m=6.0,
        caminho_reviews=tmp_path / "reviews.csv",
    )

    assert resumo["deteccoes_visuais_brutas"] == 3
    assert resumo["deteccoes_visuais_unicas"] == 2
    assert len(gdf_inv) == 2
    assert gdf_inv["court_id"].nunique() == 2


def test_conciliacao_osm_visual_e_override_revisao(tmp_path: Path) -> None:
    """Valida origens osm_e_visual, apenas_visual, apenas_osm e override em reviews.csv."""
    q1 = box(325000.0, 7390000.0, 325012.0, 7390024.0)  # OSM + visual
    q2 = box(325100.0, 7390000.0, 325112.0, 7390024.0)  # Apenas visual
    q3 = box(325200.0, 7390000.0, 325212.0, 7390024.0)  # Apenas OSM desconhecida -> incerta

    gdf_visual = gpd.GeoDataFrame(
        [
            {"tile_id": "T1", "confianca": 0.85, "geometry": q1},
            {"tile_id": "T1", "confianca": 0.80, "geometry": q2},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    )
    gdf_osm = gpd.GeoDataFrame(
        [
            {"osm_id": "way/1", "status_cobertura": "cobertura_desconhecida", "geometry": q1},
            {"osm_id": "way/3", "status_cobertura": "cobertura_desconhecida", "geometry": q3},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    )

    reviews = tmp_path / "reviews.csv"
    gdf_inv, _ = conciliar_e_deduplicar(
        gdf_visual=gdf_visual,
        gdf_osm=gdf_osm,
        caminho_reviews=reviews,
    )

    assert set(gdf_inv["origem"]) == {"osm_e_visual", "apenas_visual", "apenas_osm"}
    assert reviews.exists()

    # Simula revisao humana marcando a quadra apenas_osm (SP_Q_0003) como excluida
    linhas = reviews.read_text(encoding="utf-8").splitlines()
    atualizadas = []
    for linha in linhas:
        if linha.startswith("SP_Q_0003,"):
            atualizadas.append("SP_Q_0003,apenas_osm,incerta,excluida,telhado_confirmado_em_imagem,,,")
        else:
            atualizadas.append(linha)
    reviews.write_text("\n".join(atualizadas) + "\n", encoding="utf-8")

    gdf_revisado, _ = conciliar_e_deduplicar(
        gdf_visual=gdf_visual,
        gdf_osm=gdf_osm,
        caminho_reviews=reviews,
    )
    row_q3 = gdf_revisado[gdf_revisado["court_id"] == "SP_Q_0003"].iloc[0]
    assert row_q3["classe_inicial"] == "incerta"
    assert row_q3["classe_final"] == "excluida"
