"""Testes unitarios para metricas de auditoria, erro por bloco e geracao de evidencias."""

from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image
from shapely.geometry import Point, Polygon, box

from sp_tennis_courts.audit import (
    avaliar_deteccoes,
    executar_auditoria,
    gerar_evidencia_bloco,
    gerar_galeria_entrevista,
    preparar_blocos_para_anotacao,
)
from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO


def test_avaliar_deteccoes_cancelamento_erro_por_bloco() -> None:
    """Confirma que FP e FN podem cancelar no total, mas preservam MAE > 0 por bloco."""
    bloco1 = box(0.0, 0.0, 500.0, 500.0)
    bloco2 = box(500.0, 0.0, 1000.0, 500.0)
    gdf_blocos = gpd.GeoDataFrame(
        [{"tile_id": "B1", "geometry": bloco1}, {"tile_id": "B2", "geometry": bloco2}],
        geometry="geometry",
        crs="EPSG:31983",
    )

    # 1 quadra real no B1 (omitida) e 1 alarme falso no B2
    gdf_ref = gpd.GeoDataFrame(
        [{"geometry": box(100.0, 100.0, 112.0, 124.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    )
    gdf_pred = gpd.GeoDataFrame(
        [{"geometry": box(600.0, 100.0, 612.0, 124.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    )

    metricas = avaliar_deteccoes(gdf_ref=gdf_ref, gdf_pred=gdf_pred, gdf_blocos=gdf_blocos)
    assert metricas["tp"] == 0
    assert metricas["fp"] == 1
    assert metricas["fn"] == 1
    assert metricas["precisao"] == 0.0
    assert metricas["revocacao"] == 0.0
    assert metricas["erro_assinado_medio_bloco"] == 0.0
    assert metricas["mae_por_bloco"] == 1.0


def test_gerar_evidencia_bloco_salva_png(tmp_path: Path) -> None:
    """Verifica que o gerador de evidencias cria um PNG valido com sobreposicao."""
    caminho_tile = tmp_path / "tile.png"
    Image.new("RGB", (200, 200), (100, 120, 100)).save(caminho_tile, format="PNG")

    gdf_pred = gpd.GeoDataFrame(
        [{"classe_final": "confirmada", "geometry": box(325050.0, 7390050.0, 325070.0, 7390080.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    )

    destino = tmp_path / "evidencia.png"
    gerar_evidencia_bloco(
        caminho_tile=caminho_tile,
        janela_bbox=(325000.0, 7390000.0, 325200.0, 7390200.0),
        destino_png=destino,
        gdf_pred=gdf_pred,
    )
    assert destino.exists()
    assert destino.stat().st_size > 0


def test_gerar_evidencia_desenha_poligono_rotacionado_e_ponto(tmp_path: Path) -> None:
    """Garante que evidencias desenham o poligono real rotacionado (nao a AABB) e pontos OSM."""
    caminho_tile = tmp_path / "tile.png"
    Image.new("RGB", (200, 200), (20, 20, 20)).save(caminho_tile, format="PNG")

    # Losango rotacionado no centro (100, 100) em pixels -> (325100, 7390100) no mapa
    losango = Polygon(
        [
            (325100.0, 7390140.0),
            (325140.0, 7390100.0),
            (325100.0, 7390060.0),
            (325060.0, 7390100.0),
            (325100.0, 7390140.0),
        ]
    )
    gdf_pred = gpd.GeoDataFrame(
        [
            {
                "court_id": "SP_Q_ROT1",
                "classe_final": "confirmada",
                "prob_tenis_clip": 0.91,
                "geometry": losango,
            },
            {
                "court_id": "SP_Q_PT1",
                "classe_final": "incerta",
                "geometry": Point(325030.0, 7390030.0),
            },
        ],
        geometry="geometry",
        crs="EPSG:31983",
    )

    destino = tmp_path / "evidencia_rot.png"
    gerar_evidencia_bloco(
        caminho_tile=caminho_tile,
        janela_bbox=(325000.0, 7390000.0, 325200.0, 7390200.0),
        destino_png=destino,
        gdf_pred=gdf_pred,
    )

    arr = np.asarray(Image.open(destino))
    # O canto superior-esquerdo da AABB do losango (px=60, py=60) deve permanecer fundo escuro
    assert tuple(arr[60, 60]) == (20, 20, 20)
    # O vertice superior do losango (px=100, py=60) deve estar desenhado na cor verde de confirmada
    assert int(arr[60, 100, 1]) >= 200


def test_executar_auditoria_protege_anotacao_cega_sem_referencia(tmp_path: Path) -> None:
    """Garante que blocos de auditoria nao recebem evidencias desenhadas antes da anotacao cega."""
    tile_dev = tmp_path / "dev.png"
    tile_aud = tmp_path / "aud.png"
    Image.new("RGB", (200, 200), (100, 120, 100)).save(tile_dev, format="PNG")
    Image.new("RGB", (200, 200), (100, 120, 100)).save(tile_aud, format="PNG")

    cov = gpd.GeoDataFrame(
        [
            {
                "tile_id": "SP_DEV_1",
                "split": "dev",
                "estrato": "com_osm",
                "status_cobertura": "baixado",
                "arquivo_tile": str(tile_dev),
                "janela_minx": 325000.0,
                "janela_miny": 7390000.0,
                "janela_maxx": 325600.0,
                "janela_maxy": 7390600.0,
                "geometry": box(325050.0, 7390050.0, 325550.0, 7390550.0),
            },
            {
                "tile_id": "SP_AUD_1",
                "split": "auditoria",
                "estrato": "sem_osm",
                "status_cobertura": "baixado",
                "arquivo_tile": str(tile_aud),
                "janela_minx": 326000.0,
                "janela_miny": 7390000.0,
                "janela_maxx": 326600.0,
                "janela_maxy": 7390600.0,
                "geometry": box(326050.0, 7390050.0, 326550.0, 7390550.0),
            },
        ],
        geometry="geometry",
        crs="EPSG:31983",
    )
    caminho_cov = tmp_path / "coverage.gpkg"
    cov.to_file(caminho_cov, driver="GPKG")

    dir_ev = tmp_path / "evidencias"
    relatorio = executar_auditoria(
        caminho_coverage=caminho_cov,
        caminho_courts=tmp_path / "inexistente_courts.geojson",
        caminho_deteccoes=tmp_path / "inexistente_det.gpkg",
        caminho_osm=tmp_path / "inexistente_osm.geojson",
        caminho_referencia=tmp_path / "inexistente_ref.gpkg",
        destino_metrics=tmp_path / "metrics.json",
        diretorio_evidencias=dir_ev,
        caminho_config=CAMINHO_CONFIG_PADRAO,
    )

    assert relatorio["status"] == "aguardando_referencia_anotada"
    assert len(relatorio["evidencias_geradas"]) == 1
    assert "SP_DEV_1" in relatorio["evidencias_geradas"][0]
    assert not (dir_ev / "evidencia_SP_AUD_1.png").exists()

    destino_cega = tmp_path / "blocos_cega.gpkg"
    total_exportado = preparar_blocos_para_anotacao(caminho_coverage=caminho_cov, destino_gpkg=destino_cega)
    assert total_exportado == 1
    assert gpd.read_file(destino_cega)["tile_id"].tolist() == ["SP_AUD_1"]


def test_executar_auditoria_inclui_blocos_vazios_e_separa_candidata(tmp_path: Path) -> None:
    """Garante que blocos de auditoria sem quadras reais entram no MAE e contam FPs."""
    cov = gpd.GeoDataFrame(
        [
            {
                "tile_id": "SP_AUD_1",
                "split": "auditoria",
                "status_cobertura": "em_cache",
                "arquivo_tile": "",
                "janela_minx": 325000.0,
                "janela_miny": 7390000.0,
                "janela_maxx": 325600.0,
                "janela_maxy": 7390600.0,
                "geometry": box(325050.0, 7390050.0, 325550.0, 7390550.0),
            },
            {
                "tile_id": "SP_AUD_2_VAZIO",
                "split": "auditoria",
                "status_cobertura": "em_cache",
                "arquivo_tile": "",
                "janela_minx": 326000.0,
                "janela_miny": 7390000.0,
                "janela_maxx": 326600.0,
                "janela_maxy": 7390600.0,
                "geometry": box(326050.0, 7390050.0, 326550.0, 7390550.0),
            },
        ],
        geometry="geometry",
        crs="EPSG:31983",
    )
    caminho_cov = tmp_path / "coverage.gpkg"
    cov.to_file(caminho_cov, driver="GPKG")

    # Referencia tem apenas 1 quadra em SP_AUD_1; SP_AUD_2_VAZIO nao tem nenhuma quadra real
    caminho_ref = tmp_path / "referencia_auditoria.gpkg"
    gpd.GeoDataFrame(
        [{"tile_id": "SP_AUD_1", "geometry": box(325100.0, 7390100.0, 325112.0, 7390124.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_file(caminho_ref, driver="GPKG")

    # Inventario tem 1 confirmada (TP) em SP_AUD_1 e 1 candidata (FP) no bloco vazio SP_AUD_2_VAZIO
    caminho_courts = tmp_path / "courts.geojson"
    gpd.GeoDataFrame(
        [
            {"classe_final": "confirmada", "geometry": box(325100.0, 7390100.0, 325112.0, 7390124.0)},
            {"classe_final": "candidata", "geometry": box(326100.0, 7390100.0, 326112.0, 7390124.0)},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_crs("EPSG:4326").to_file(caminho_courts, driver="GeoJSON")

    relatorio = executar_auditoria(
        caminho_coverage=caminho_cov,
        caminho_courts=caminho_courts,
        caminho_deteccoes=tmp_path / "inexistente_det.gpkg",
        caminho_osm=tmp_path / "inexistente_osm.geojson",
        caminho_referencia=caminho_ref,
        destino_metrics=tmp_path / "metrics.json",
        diretorio_evidencias=tmp_path / "ev",
        caminho_config=CAMINHO_CONFIG_PADRAO,
    )

    assert relatorio["status"] == "auditoria_concluida"
    comp_conf = relatorio["comparacao"]["inventario_confirmado"]
    comp_cand = relatorio["comparacao"]["inventario_confirmado_e_candidato"]

    assert comp_conf["n_blocos"] == 2
    assert comp_conf["tp"] == 1
    assert comp_conf["fp"] == 0
    assert comp_cand["n_blocos"] == 2
    assert comp_cand["tp"] == 1
    assert comp_cand["fp"] == 1
    assert comp_cand["mae_por_bloco"] == 0.5


def test_gerar_galeria_entrevista_cobre_quatro_casos_e_protege_auditoria(tmp_path: Path) -> None:
    """Valida geracao dos 4 casos curados e protecao do split auditoria sem referencia."""
    tile_dev = tmp_path / "dev.png"
    tile_aud = tmp_path / "aud.png"
    Image.new("RGB", (400, 400), (80, 120, 80)).save(tile_dev, format="PNG")
    Image.new("RGB", (400, 400), (80, 120, 80)).save(tile_aud, format="PNG")

    cov = gpd.GeoDataFrame(
        [
            {
                "tile_id": "SP_DEV_1",
                "split": "dev",
                "status_cobertura": "em_cache",
                "arquivo_tile": str(tile_dev),
                "janela_minx": 325000.0,
                "janela_miny": 7390000.0,
                "janela_maxx": 325600.0,
                "janela_maxy": 7390600.0,
                "geometry": box(325050.0, 7390050.0, 325550.0, 7390550.0),
            },
            {
                "tile_id": "SP_AUD_1",
                "split": "auditoria",
                "status_cobertura": "em_cache",
                "arquivo_tile": str(tile_aud),
                "janela_minx": 326000.0,
                "janela_miny": 7390000.0,
                "janela_maxx": 326600.0,
                "janela_maxy": 7390600.0,
                "geometry": box(326050.0, 7390050.0, 326550.0, 7390550.0),
            },
        ],
        geometry="geometry",
        crs="EPSG:31983",
    )

    courts = gpd.GeoDataFrame(
        [
            # Par adjacente fora do OSM (16 m entre centros)
            {
                "court_id": "SP_Q_A1",
                "origem": "apenas_visual",
                "classe_final": "candidata",
                "veredicto_clip": "aprovado_visual",
                "classe_predita_clip": "quadra_tenis_descoberta",
                "prob_tenis_clip": 0.94,
                "confianca": 0.85,
                "geometry": box(325100.0, 7390100.0, 325112.0, 7390136.0),
            },
            {
                "court_id": "SP_Q_A2",
                "origem": "apenas_visual",
                "classe_final": "candidata",
                "veredicto_clip": "aprovado_visual",
                "classe_predita_clip": "quadra_tenis_descoberta",
                "prob_tenis_clip": 0.91,
                "confianca": 0.83,
                "geometry": box(325116.0, 7390100.0, 325128.0, 7390136.0),
            },
            # Confusao rejeitada
            {
                "court_id": "SP_Q_REJ",
                "origem": "apenas_visual",
                "classe_final": "excluida",
                "veredicto_clip": "rejeitado_visual",
                "classe_predita_clip": "outro_esporte",
                "prob_tenis_clip": 0.08,
                "confianca": 0.80,
                "geometry": box(325300.0, 7390300.0, 325312.0, 7390336.0),
            },
        ],
        geometry="geometry",
        crs="EPSG:31983",
    )

    dir_gal = tmp_path / "ev"
    gal_sem_ref = gerar_galeria_entrevista(cov=cov, courts=courts, diretorio_evidencias=dir_gal, ref=None)
    assert set(gal_sem_ref.keys()) == {"acerto_fora_osm", "confusao_filtrada_clip", "quadras_adjacentes_clube"}

    # Com referencia incluindo 1 omissao no bloco de auditoria
    ref = gpd.GeoDataFrame(
        [{"geometry": box(326200.0, 7390200.0, 326212.0, 7390236.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    )
    gal_com_ref = gerar_galeria_entrevista(cov=cov, courts=courts, diretorio_evidencias=dir_gal, ref=ref)
    assert "omissao_auditoria" in gal_com_ref
    assert Path(gal_com_ref["omissao_auditoria"]).exists()
