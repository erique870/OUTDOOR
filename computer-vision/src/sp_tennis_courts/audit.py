"""Auditoria independente: correspondencia 1-a-1, metricas de contagem e evidencias visuais."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
from PIL import Image, ImageDraw

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.logging_utils import configurar_logger
from sp_tennis_courts.reconcile import _mesma_quadra_fisica


def _parear_um_para_um(
    gdf_ref: gpd.GeoDataFrame,
    gdf_pred: gpd.GeoDataFrame,
    iou_minimo: float = 0.30,
    dist_max_centroide_m: float = 6.0,
) -> tuple[int, int, int]:
    """Faz correspondencia 1-a-1 entre referencia e predicao e retorna (tp, fp, fn)."""
    usados_pred: set[int] = set()
    tp = 0

    for _, row_ref in gdf_ref.iterrows():
        geom_ref = row_ref["geometry"]
        melhor_idx: int | None = None
        melhor_dist = float("inf")

        for idx_p, row_pred in gdf_pred.iterrows():
            if int(idx_p) in usados_pred:
                continue
            geom_pred = row_pred["geometry"]
            if _mesma_quadra_fisica(geom_ref, geom_pred, iou_minimo, dist_max_centroide_m):
                dist = float(geom_ref.centroid.distance(geom_pred.centroid))
                if dist < melhor_dist:
                    melhor_dist = dist
                    melhor_idx = int(idx_p)

        if melhor_idx is not None:
            usados_pred.add(melhor_idx)
            tp += 1

    fp = int(len(gdf_pred) - tp)
    fn = int(len(gdf_ref) - tp)
    return tp, fp, fn


def avaliar_deteccoes(
    gdf_ref: gpd.GeoDataFrame,
    gdf_pred: gpd.GeoDataFrame,
    gdf_blocos: gpd.GeoDataFrame,
    iou_minimo: float = 0.30,
    dist_max_centroide_m: float = 6.0,
) -> dict[str, Any]:
    """Calcula TP/FP/FN, precisao, revocacao e erro de contagem por bloco."""
    tp, fp, fn = _parear_um_para_um(
        gdf_ref=gdf_ref,
        gdf_pred=gdf_pred,
        iou_minimo=iou_minimo,
        dist_max_centroide_m=dist_max_centroide_m,
    )

    denom_prec = tp + fp
    denom_rec = tp + fn
    precisao = round(tp / denom_prec, 4) if denom_prec > 0 else None
    revocacao = round(tp / denom_rec, 4) if denom_rec > 0 else None
    f1 = (
        round(2 * precisao * revocacao / (precisao + revocacao), 4)
        if precisao is not None and revocacao is not None and (precisao + revocacao) > 0
        else None
    )

    erros_assinados: list[int] = []
    erros_absolutos: list[int] = []
    for _, bloco in gdf_blocos.iterrows():
        geom_bloco = bloco["geometry"]
        n_ref = int(gdf_ref.geometry.centroid.within(geom_bloco).sum()) if not gdf_ref.empty else 0
        n_pred = int(gdf_pred.geometry.centroid.within(geom_bloco).sum()) if not gdf_pred.empty else 0
        err = n_pred - n_ref
        erros_assinados.append(err)
        erros_absolutos.append(abs(err))

    n_blocos = len(gdf_blocos)
    return {
        "n_blocos": n_blocos,
        "total_referencia": int(len(gdf_ref)),
        "total_predito": int(len(gdf_pred)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "denominador_precisao": denom_prec,
        "denominador_revocacao": denom_rec,
        "precisao": precisao,
        "revocacao": revocacao,
        "f1": f1,
        "erro_assinado_medio_bloco": round(sum(erros_assinados) / n_blocos, 4) if n_blocos > 0 else None,
        "mae_por_bloco": round(sum(erros_absolutos) / n_blocos, 4) if n_blocos > 0 else None,
    }


def _mapa_para_pixel_bbox(
    geom: Any,
    janela_bbox: tuple[float, float, float, float],
    largura_px: int,
    altura_px: int,
) -> tuple[float, float, float, float]:
    """Converte bounds de uma geometria EPSG:31983 para caixa em pixels na imagem."""
    g_minx, g_miny, g_maxx, g_maxy = geom.bounds
    j_minx, j_miny, j_maxx, j_maxy = janela_bbox
    res_x = (j_maxx - j_minx) / float(largura_px)
    res_y = (j_maxy - j_miny) / float(altura_px)

    px1 = (g_minx - j_minx) / res_x
    px2 = (g_maxx - j_minx) / res_x
    py1 = (j_maxy - g_maxy) / res_y
    py2 = (j_maxy - g_miny) / res_y
    return px1, py1, px2, py2


def _mapa_para_pixel_pontos(
    coords: Any,
    janela_bbox: tuple[float, float, float, float],
    largura_px: int,
    altura_px: int,
) -> list[tuple[float, float]]:
    """Converte sequencia de coordenadas EPSG:31983 para pontos em pixels na imagem."""
    j_minx, j_miny, j_maxx, j_maxy = janela_bbox
    res_x = (j_maxx - j_minx) / float(largura_px)
    res_y = (j_maxy - j_miny) / float(altura_px)
    return [((float(x) - j_minx) / res_x, (j_maxy - float(y)) / res_y) for x, y in coords]


def _desenhar_geometria_evidencia(
    desenho: ImageDraw.ImageDraw,
    geom: Any,
    janela_bbox: tuple[float, float, float, float],
    largura_px: int,
    altura_px: int,
    cor: tuple[int, int, int],
    largura_linha: int = 3,
    rotulo: str = "",
) -> None:
    """Desenha poligono real (inclusive rotacionado) ou ponto sobre a imagem de evidencia."""
    if geom is None or geom.is_empty:
        return

    if geom.geom_type == "MultiPolygon":
        for parte in geom.geoms:
            _desenhar_geometria_evidencia(
                desenho, parte, janela_bbox, largura_px, altura_px, cor, largura_linha, rotulo=""
            )
        if rotulo:
            px1, py1, _, _ = _mapa_para_pixel_bbox(geom, janela_bbox, largura_px, altura_px)
            desenho.text((max(2.0, px1), max(2.0, py1 - 12.0)), rotulo, fill=cor)
        return

    if geom.geom_type == "Polygon":
        pontos = _mapa_para_pixel_pontos(geom.exterior.coords, janela_bbox, largura_px, altura_px)
        if len(pontos) >= 3:
            desenho.polygon(pontos, outline=cor, width=largura_linha)
        if rotulo and pontos:
            min_x = min(p[0] for p in pontos)
            min_y = min(p[1] for p in pontos)
            desenho.text((max(2.0, min_x), max(2.0, min_y - 12.0)), rotulo, fill=cor)
        return

    # Fallback para Point ou outras geometrias (ex.: nos OSM)
    centro = geom.centroid
    pts = _mapa_para_pixel_pontos([(centro.x, centro.y)], janela_bbox, largura_px, altura_px)
    if pts:
        cx, cy = pts[0]
        raio = 8.0
        desenho.ellipse([cx - raio, cy - raio, cx + raio, cy + raio], outline=cor, width=largura_linha)
        if rotulo:
            desenho.text((max(2.0, cx + raio + 2.0), max(2.0, cy - 6.0)), rotulo, fill=cor)


def gerar_evidencia_bloco(
    caminho_tile: Path,
    janela_bbox: tuple[float, float, float, float],
    destino_png: Path,
    gdf_pred: gpd.GeoDataFrame | None = None,
    gdf_ref: gpd.GeoDataFrame | None = None,
) -> Path:
    """Desenha poligonos reais de predicao/referencia sobre o recorte PNG para inspecao visual."""
    cores_classe = {
        "confirmada": (0, 230, 80),
        "candidata": (255, 165, 0),
        "incerta": (255, 220, 0),
        "excluida": (230, 50, 50),
    }

    with Image.open(caminho_tile) as img:
        rgb = img.convert("RGB")
        largura_px, altura_px = rgb.size
        desenho = ImageDraw.Draw(rgb)

        if gdf_ref is not None and not gdf_ref.empty:
            for _, row in gdf_ref.iterrows():
                _desenhar_geometria_evidencia(
                    desenho,
                    row["geometry"],
                    janela_bbox,
                    largura_px,
                    altura_px,
                    cor=(0, 220, 255),
                    largura_linha=3,
                    rotulo="REF",
                )

        if gdf_pred is not None and not gdf_pred.empty:
            for _, row in gdf_pred.iterrows():
                classe = str(row.get("classe_final", row.get("classe_inicial", "candidata")))
                cor = cores_classe.get(classe, (230, 50, 50))
                largura_linha = 2 if classe == "excluida" else 3

                partes_rotulo: list[str] = []
                cid = str(row.get("court_id") or "").strip()
                if cid:
                    partes_rotulo.append(cid)
                prob_clip = row.get("prob_tenis_clip")
                if prob_clip is not None and str(prob_clip) not in {"", "nan", "None"}:
                    try:
                        partes_rotulo.append(f"CLIP:{float(prob_clip):.2f}")
                    except (TypeError, ValueError):
                        pass

                _desenhar_geometria_evidencia(
                    desenho,
                    row["geometry"],
                    janela_bbox,
                    largura_px,
                    altura_px,
                    cor=cor,
                    largura_linha=largura_linha,
                    rotulo=" ".join(partes_rotulo),
                )

        destino_png.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(destino_png, format="PNG")
    return destino_png


def preparar_blocos_para_anotacao(
    caminho_coverage: Path = PASTA_CV / "outputs/coverage.gpkg",
    destino_gpkg: Path = PASTA_CV / "data/interim/blocos_para_anotacao_cega.gpkg",
) -> int:
    """Exporta os blocos do split auditoria sem predicoes para anotacao cega no QGIS."""
    cov = gpd.read_file(caminho_coverage)
    if "split" in cov.columns:
        blocos_aud = cov[cov["split"] == "auditoria"].copy()
    else:
        blocos_aud = cov.copy()

    colunas = [c for c in ["tile_id", "estrato", "arquivo_tile", "geometry"] if c in blocos_aud.columns]
    blocos_limpos = blocos_aud[colunas].reset_index(drop=True)
    destino_gpkg.parent.mkdir(parents=True, exist_ok=True)
    blocos_limpos.to_file(destino_gpkg, driver="GPKG")
    return int(len(blocos_limpos))


def executar_auditoria(
    caminho_coverage: Path = PASTA_CV / "outputs/coverage.gpkg",
    caminho_courts: Path = PASTA_CV / "outputs/courts.geojson",
    caminho_deteccoes: Path = PASTA_CV / "data/interim/deteccoes_brutas.gpkg",
    caminho_osm: Path = PASTA_CV / "data/interim/osm_tennis_sp.geojson",
    caminho_referencia: Path = PASTA_CV / "data/processed/referencia_auditoria.gpkg",
    destino_metrics: Path = PASTA_CV / "outputs/metrics.json",
    diretorio_evidencias: Path = PASTA_CV / "report/evidencias",
    caminho_config: Path = CAMINHO_CONFIG_PADRAO,
    max_evidencias: int = 4,
) -> dict[str, Any]:
    """Executa auditoria (quando ha referencia anotada) e gera evidencias visuais."""
    definicoes = carregar_definicoes(caminho_config)
    crs_trabalho = definicoes["projeto"]["crs_trabalho"]
    iou_min = float(definicoes["deduplicacao"]["iou_minimo_mesma_quadra"])
    dist_max = float(definicoes["deduplicacao"]["distancia_maxima_centroide_m"])

    cov = gpd.read_file(caminho_coverage).to_crs(crs_trabalho) if caminho_coverage.exists() else gpd.GeoDataFrame()
    courts = gpd.read_file(caminho_courts).to_crs(crs_trabalho) if caminho_courts.exists() else gpd.GeoDataFrame()
    det_brutas = gpd.read_file(caminho_deteccoes).to_crs(crs_trabalho) if caminho_deteccoes.exists() else gpd.GeoDataFrame()
    osm = gpd.read_file(caminho_osm).to_crs(crs_trabalho) if caminho_osm.exists() else gpd.GeoDataFrame()

    tem_referencia = caminho_referencia.exists()
    evidencias_geradas: list[str] = []
    if not cov.empty:
        validos = cov[cov["status_cobertura"].isin(["baixado", "em_cache"])].copy()
        # Protege anotacao cega: antes de existir referencia, gera evidencias apenas de blocos dev
        if not tem_referencia and "split" in validos.columns:
            validos = validos[validos["split"] == "dev"].copy()

        for _, bloco in validos.head(max_evidencias).iterrows():
            raw_arq = str(bloco.get("arquivo_tile") or "").strip()
            if not raw_arq:
                continue
            arq_tile = Path(raw_arq)
            if not arq_tile.is_file():
                continue
            jbox = (
                float(bloco["janela_minx"]),
                float(bloco["janela_miny"]),
                float(bloco["janela_maxx"]),
                float(bloco["janela_maxy"]),
            )
            preds_bloco = (
                courts[courts.geometry.centroid.within(bloco["geometry"])]
                if not courts.empty
                else None
            )
            destino_ev = diretorio_evidencias / f"evidencia_{bloco['tile_id']}.png"
            gerar_evidencia_bloco(arq_tile, jbox, destino_ev, gdf_pred=preds_bloco)
            evidencias_geradas.append(str(destino_ev))

    if not tem_referencia:
        relatorio = {
            "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "aguardando_referencia_anotada",
            "observacao": (
                "Arquivo referencia_auditoria.gpkg nao encontrado; geradas apenas evidencias visuais "
                "em blocos dev para preservar a anotacao cega da auditoria."
            ),
            "evidencias_geradas": evidencias_geradas,
        }
    else:
        ref = gpd.read_file(caminho_referencia).to_crs(crs_trabalho)
        if not cov.empty and "split" in cov.columns:
            blocos_aud = cov[cov["split"] == "auditoria"].copy()
        elif not cov.empty and "tile_id" in ref.columns:
            blocos_aud = cov[cov["tile_id"].isin(ref["tile_id"].unique())].copy()
        else:
            blocos_aud = cov
        area_aud = blocos_aud.geometry.union_all() if not blocos_aud.empty else None

        def _recortar(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
            if gdf.empty or area_aud is None:
                return gdf
            return gdf[gdf.geometry.centroid.within(area_aud)].copy()

        courts_conf = courts[courts["classe_final"] == "confirmada"] if not courts.empty else courts
        courts_conf_e_cand = (
            courts[courts["classe_final"].isin(["confirmada", "candidata"])]
            if not courts.empty
            else courts
        )
        osm_nao_coberto = osm[osm["status_cobertura"] != "coberta_excluida"] if not osm.empty else osm

        relatorio = {
            "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "auditoria_concluida",
            "comparacao": {
                "osm_puro": avaliar_deteccoes(ref, _recortar(osm_nao_coberto), blocos_aud, iou_min, dist_max),
                "detector_bruto": avaliar_deteccoes(ref, _recortar(det_brutas), blocos_aud, iou_min, dist_max),
                "inventario_confirmado": avaliar_deteccoes(ref, _recortar(courts_conf), blocos_aud, iou_min, dist_max),
                "inventario_confirmado_e_candidato": avaliar_deteccoes(
                    ref, _recortar(courts_conf_e_cand), blocos_aud, iou_min, dist_max
                ),
            },
            "evidencias_geradas": evidencias_geradas,
        }

    destino_metrics.parent.mkdir(parents=True, exist_ok=True)
    destino_metrics.write_text(json.dumps(relatorio, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return relatorio


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para auditoria independente e geracao de evidencias."""
    parser = argparse.ArgumentParser(description="Auditoria independente e geracao de evidencias.")
    parser.add_argument(
        "--preparar-anotacao",
        action="store_true",
        help="Exporta os blocos de auditoria limpos para anotacao cega no QGIS.",
    )
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.audit")
    if args.preparar_anotacao:
        total = preparar_blocos_para_anotacao()
        logger.info("Exportados %d blocos de auditoria limpos para anotacao cega.", total)
        return 0

    logger.info("Executando auditoria e geracao de evidencias visuais...")
    relatorio = executar_auditoria()
    logger.info(
        "Auditoria finalizada: status=%s, evidencias=%d",
        relatorio["status"],
        len(relatorio["evidencias_geradas"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
