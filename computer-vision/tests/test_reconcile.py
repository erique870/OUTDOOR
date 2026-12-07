"""Testes unitarios para conciliacao OSM + visual, estabilidade de IDs e mesclagem de revisoes."""

from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from sp_tennis_courts.reconcile import conciliar_e_deduplicar


def test_deduplicacao_clube_duas_quadras_contiguas_com_repeticao(tmp_path: Path) -> None:
    """Caso do enunciado: 2 quadras lado a lado + 1 repeticao em bloco vizinho -> 2 IDs."""
    quadra_a = box(325000.0, 7390000.0, 325011.0, 7390024.0)
    quadra_b = box(325014.0, 7390000.0, 325025.0, 7390024.0)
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


def test_court_id_estavel_ao_inserir_quadra_mais_a_oeste(tmp_path: Path) -> None:
    """Garante que inserir uma quadra mais a oeste nao altera os court_ids existentes."""
    q1 = box(325100.0, 7390000.0, 325112.0, 7390024.0)
    q2 = box(325200.0, 7390000.0, 325212.0, 7390024.0)
    q0_oeste = box(325000.0, 7390000.0, 325012.0, 7390024.0)

    gdf_osm_vazio = gpd.GeoDataFrame(
        columns=["osm_id", "status_cobertura", "geometry"],
        geometry="geometry",
        crs="EPSG:31983",
    )

    inv_antes, _ = conciliar_e_deduplicar(
        gdf_visual=gpd.GeoDataFrame(
            [{"tile_id": "T1", "confianca": 0.85, "geometry": q1}, {"tile_id": "T1", "confianca": 0.80, "geometry": q2}],
            geometry="geometry",
            crs="EPSG:31983",
        ),
        gdf_osm=gdf_osm_vazio,
    )
    ids_antes = set(inv_antes["court_id"])

    inv_depois, _ = conciliar_e_deduplicar(
        gdf_visual=gpd.GeoDataFrame(
            [
                {"tile_id": "T0", "confianca": 0.82, "geometry": q0_oeste},
                {"tile_id": "T1", "confianca": 0.85, "geometry": q1},
                {"tile_id": "T1", "confianca": 0.80, "geometry": q2},
            ],
            geometry="geometry",
            crs="EPSG:31983",
        ),
        gdf_osm=gdf_osm_vazio,
    )
    ids_depois = set(inv_depois["court_id"])
    assert ids_antes.issubset(ids_depois)


def test_conciliacao_classes_honestas_e_mesclagem_reviews(tmp_path: Path) -> None:
    """Valida classe candidata para nao revisadas e preservacao de revisoes ao mesclar."""
    q1 = box(325000.0, 7390000.0, 325012.0, 7390024.0)  # OSM + visual -> candidata
    q2 = box(325100.0, 7390000.0, 325112.0, 7390024.0)  # Apenas visual -> candidata
    q3 = box(325200.0, 7390000.0, 325212.0, 7390024.0)  # Apenas OSM desconhecida -> incerta

    gdf_visual = gpd.GeoDataFrame(
        [{"tile_id": "T1", "confianca": 0.85, "geometry": q1}, {"tile_id": "T1", "confianca": 0.80, "geometry": q2}],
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
    gdf_inv, _ = conciliar_e_deduplicar(gdf_visual=gdf_visual, gdf_osm=gdf_osm, caminho_reviews=reviews)

    assert set(gdf_inv["origem"]) == {"osm_e_visual", "apenas_visual", "apenas_osm"}
    # Nenhuma quadra nao revisada com tag desconhecida deve ser promovida a confirmada
    assert "confirmada" not in set(gdf_inv["classe_inicial"])

    cid_q3 = gdf_inv[gdf_inv["origem"] == "apenas_osm"].iloc[0]["court_id"]
    linhas = reviews.read_text(encoding="utf-8").splitlines()
    atualizadas = [
        f"{cid_q3},apenas_osm,incerta,excluida,telhado_confirmado_em_imagem,,way/3,"
        if l.startswith(f"{cid_q3},")
        else l
        for l in linhas
    ]
    reviews.write_text("\n".join(atualizadas) + "\n", encoding="utf-8")

    # Adiciona uma nova quadra e verifica que a revisao de q3 e preservada na mesclagem
    q4 = box(325300.0, 7390000.0, 325312.0, 7390024.0)
    gdf_visual_exp = gpd.GeoDataFrame(
        [
            {"tile_id": "T1", "confianca": 0.85, "geometry": q1},
            {"tile_id": "T1", "confianca": 0.80, "geometry": q2},
            {"tile_id": "T2", "confianca": 0.88, "geometry": q4},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    )
    gdf_revisado, _ = conciliar_e_deduplicar(gdf_visual=gdf_visual_exp, gdf_osm=gdf_osm, caminho_reviews=reviews)

    row_q3 = gdf_revisado[gdf_revisado["court_id"] == cid_q3].iloc[0]
    assert row_q3["classe_inicial"] == "incerta"
    assert row_q3["classe_final"] == "excluida"
    assert cid_q3 in reviews.read_text(encoding="utf-8")
    assert len(gdf_revisado) == 4


def test_mesclar_reviews_preserva_revisao_fora_do_recorte(tmp_path: Path) -> None:
    """Garante que revisoes humanas ja salvas de outro recorte nao sejam perdidas."""
    reviews = tmp_path / "reviews.csv"
    reviews.write_text(
        "court_id,origem,classe_inicial,classe_revisada,motivo_revisao,tile_id,osm_id,confianca\n"
        "SP_Q_FORA0001,apenas_visual,candidata,confirmada,revisada_antes,SP_999_999,,0.82\n",
        encoding="utf-8",
    )

    q_atual = box(325000.0, 7390000.0, 325012.0, 7390024.0)
    gdf_visual = gpd.GeoDataFrame(
        [{"tile_id": "SP_001_001", "confianca": 0.75, "geometry": q_atual}],
        geometry="geometry",
        crs="EPSG:31983",
    )
    gdf_osm = gpd.GeoDataFrame(
        columns=["osm_id", "status_cobertura", "geometry"],
        geometry="geometry",
        crs="EPSG:31983",
    )

    conciliar_e_deduplicar(gdf_visual=gdf_visual, gdf_osm=gdf_osm, caminho_reviews=reviews)
    conteudo = reviews.read_text(encoding="utf-8")
    assert "SP_Q_FORA0001" in conteudo
    assert "revisada_antes" in conteudo
