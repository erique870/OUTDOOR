"""Auditoria independente: correspondencia 1-a-1, metricas de contagem e evidencias visuais."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
from PIL import Image, ImageDraw, ImageFont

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


def _carregar_fonte_audit(tamanho: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Carrega fonte legivel para legendas dos recortes curados."""
    for caminho in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(caminho).is_file():
            try:
                return ImageFont.truetype(caminho, size=tamanho)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=tamanho)
    except TypeError:
        return ImageFont.load_default()


def _salvar_recorte_curado(
    caminho_tile: Path,
    janela_bbox: tuple[float, float, float, float],
    centro_xy: tuple[float, float],
    destino_png: Path,
    titulo: str,
    detalhes: str,
    gdf_pred: gpd.GeoDataFrame | None = None,
    gdf_ref: gpd.GeoDataFrame | None = None,
    lado_recorte_m: float = 130.0,
    tamanho_saida_px: int = 720,
) -> Path:
    """Recorta zoom ao redor do alvo, desenha poligonos e anexa faixa de metadados."""
    with Image.open(caminho_tile) as img:
        rgb = img.convert("RGB")
        largura_px, altura_px = rgb.size
        j_minx, j_miny, j_maxx, j_maxy = janela_bbox
        res_x = (j_maxx - j_minx) / float(largura_px)
        res_y = (j_maxy - j_miny) / float(altura_px)

        meio = lado_recorte_m / 2.0
        r_minx = max(j_minx, centro_xy[0] - meio)
        r_maxx = min(j_maxx, centro_xy[0] + meio)
        r_miny = max(j_miny, centro_xy[1] - meio)
        r_maxy = min(j_maxy, centro_xy[1] + meio)

        px1 = max(0, int(round((r_minx - j_minx) / res_x)))
        px2 = min(largura_px, int(round((r_maxx - j_minx) / res_x)))
        py1 = max(0, int(round((j_maxy - r_maxy) / res_y)))
        py2 = min(altura_px, int(round((j_maxy - r_miny) / res_y)))

        sub_bbox = (
            j_minx + px1 * res_x,
            j_maxy - py2 * res_y,
            j_minx + px2 * res_x,
            j_maxy - py1 * res_y,
        )
        crop = rgb.crop((px1, py1, px2, py2)).resize(
            (tamanho_saida_px, tamanho_saida_px), Image.Resampling.BILINEAR
        )

    desenho = ImageDraw.Draw(crop)
    cores_classe = {
        "confirmada": (0, 230, 80),
        "candidata": (255, 165, 0),
        "incerta": (255, 220, 0),
        "excluida": (230, 50, 50),
    }

    if gdf_ref is not None and not gdf_ref.empty:
        for _, row in gdf_ref.iterrows():
            _desenhar_geometria_evidencia(
                desenho, row["geometry"], sub_bbox, tamanho_saida_px, tamanho_saida_px,
                cor=(0, 220, 255), largura_linha=3, rotulo="REF",
            )

    if gdf_pred is not None and not gdf_pred.empty:
        for _, row in gdf_pred.iterrows():
            classe = str(row.get("classe_final", row.get("classe_inicial", "candidata")))
            cor = cores_classe.get(classe, (230, 50, 50))
            cid = str(row.get("court_id") or "").strip()
            prob = row.get("prob_tenis_clip")
            rot = f"{cid} ({float(prob):.2f})" if cid and prob is not None and str(prob) not in {"", "nan", "None"} else cid
            _desenhar_geometria_evidencia(
                desenho, row["geometry"], sub_bbox, tamanho_saida_px, tamanho_saida_px,
                cor=cor, largura_linha=3, rotulo=rot,
            )

    barra_h = 84
    painel = Image.new("RGB", (tamanho_saida_px, tamanho_saida_px + barra_h), (24, 28, 36))
    painel.paste(crop, (0, 0))
    draw_p = ImageDraw.Draw(painel)
    f_tit = _carregar_fonte_audit(18)
    f_det = _carregar_fonte_audit(14)
    draw_p.text((16, tamanho_saida_px + 12), titulo, font=f_tit, fill=(248, 250, 252))
    draw_p.text((16, tamanho_saida_px + 42), detalhes, font=f_det, fill=(203, 213, 225))

    destino_png.parent.mkdir(parents=True, exist_ok=True)
    painel.save(destino_png, format="PNG")
    return destino_png


def gerar_galeria_entrevista(
    cov: gpd.GeoDataFrame,
    courts: gpd.GeoDataFrame,
    diretorio_evidencias: Path = PASTA_CV / "report/evidencias",
    ref: gpd.GeoDataFrame | None = None,
    iou_minimo: float = 0.30,
    dist_max_centroide_m: float = 6.0,
) -> dict[str, str]:
    """Gera recortes curados para defesa tecnica (respeitando anotacao cega quando sem referencia)."""
    galeria: dict[str, str] = {}
    if cov.empty or courts.empty:
        return galeria

    validos = cov[cov["status_cobertura"].isin(["baixado", "em_cache"])].copy()
    if ref is None and "split" in validos.columns:
        validos = validos[validos["split"] != "auditoria"].copy()
    if validos.empty:
        return galeria

    area_permitida = validos.geometry.union_all()
    c_perm = courts[courts.geometry.centroid.within(area_permitida)].copy()
    if c_perm.empty:
        return galeria

    def _bloco_para_geom(geom: Any) -> Any:
        c = geom.centroid
        m = validos[validos.geometry.contains(c)]
        if m.empty:
            m = validos[validos.geometry.intersects(geom)]
        if m.empty:
            return None
        b = m.iloc[0]
        arq = Path(str(b.get("arquivo_tile") or "").strip())
        return (b, arq) if arq.is_file() else None

    # Caso 1: Acerto visual fora do cadastro OSM (prioriza poligono rotacionado sobre fallback quadrado)
    if {"origem", "veredicto_clip"}.issubset(c_perm.columns):
        fora_osm = c_perm[
            (c_perm["origem"] == "apenas_visual") & (c_perm["veredicto_clip"] == "aprovado_visual")
        ].copy()
        if not fora_osm.empty:
            fora_osm["_nao_fb"] = (fora_osm.geometry.area - 576.0).abs() > 1.0
            fora_osm = fora_osm.sort_values(["_nao_fb", "confianca", "prob_tenis_clip"], ascending=[False, False, False])
        for _, row in fora_osm.iterrows():
            info = _bloco_para_geom(row["geometry"])
            if info is None:
                continue
            b, arq = info
            jbox = (float(b["janela_minx"]), float(b["janela_miny"]), float(b["janela_maxx"]), float(b["janela_maxy"]))
            c = row["geometry"].centroid
            preds = fora_osm[fora_osm["court_id"] == row["court_id"]]
            dest = diretorio_evidencias / "caso_1_acerto_fora_osm.png"
            _salvar_recorte_curado(
                arq, jbox, (c.x, c.y), dest,
                titulo=f"Caso 1: Acerto fora do OSM | {row['court_id']} ({b['tile_id']})",
                detalhes=f"origem=apenas_visual | classe={row.get('classe_final')} | CLIP={row.get('prob_tenis_clip')} | ORTO_RGB_2020",
                gdf_pred=preds,
            )
            galeria["acerto_fora_osm"] = str(dest)
            break

        # Caso 2: Confusao geometrica filtrada pelo verificador CLIP
        rejeitados = c_perm[
            (c_perm["origem"] == "apenas_visual") & (c_perm["veredicto_clip"] == "rejeitado_visual")
        ].copy()
        if not rejeitados.empty:
            prio_cls = {"outro_esporte": 0, "quadra_coberta": 1, "telhado_ou_edificio": 2, "vegetacao_ou_rua": 3}
            rejeitados["_p"] = rejeitados["classe_predita_clip"].map(prio_cls).fillna(4)
            rejeitados["_nao_fb"] = (rejeitados.geometry.area - 576.0).abs() > 1.0
            rejeitados = rejeitados.sort_values(["_p", "_nao_fb", "confianca"], ascending=[True, False, False])
            for _, row in rejeitados.iterrows():
                info = _bloco_para_geom(row["geometry"])
                if info is None:
                    continue
                b, arq = info
                jbox = (float(b["janela_minx"]), float(b["janela_miny"]), float(b["janela_maxx"]), float(b["janela_maxy"]))
                c = row["geometry"].centroid
                preds = c_perm[c_perm["court_id"] == row["court_id"]]
                dest = diretorio_evidencias / "caso_2_confusao_filtrada_clip.png"
                _salvar_recorte_curado(
                    arq, jbox, (c.x, c.y), dest,
                    titulo=f"Caso 2: Confusao rejeitada pelo CLIP | {row['court_id']} ({b['tile_id']})",
                    detalhes=(
                        f"conf_geom={row.get('confianca')} | pred_CLIP={row.get('classe_predita_clip')} "
                        f"({row.get('prob_tenis_clip')}) -> classe={row.get('classe_final')}"
                    ),
                    gdf_pred=preds,
                )
                galeria["confusao_filtrada_clip"] = str(dest)
                break

        # Caso 3: Par de quadras adjacentes preservadas com IDs distintos (prioriza poligonos nao-fallback)
        aprov = c_perm[c_perm["veredicto_clip"] == "aprovado_visual"].copy()
        if not aprov.empty:
            aprov["_nao_fb"] = (aprov.geometry.area - 576.0).abs() > 1.0
            aprov["_tem_osm"] = aprov["origem"].isin(["apenas_osm", "osm_e_visual"])
            aprov = aprov.sort_values(["_nao_fb", "_tem_osm", "prob_tenis_clip"], ascending=[False, False, False]).reset_index(drop=True)
        for i in range(len(aprov)):
            ga = aprov.iloc[i]["geometry"]
            encontrou = False
            for j in range(i + 1, len(aprov)):
                if bool(aprov.iloc[i].get("_nao_fb", True)) and not bool(aprov.iloc[j].get("_nao_fb", True)):
                    continue
                gb = aprov.iloc[j]["geometry"]
                d = float(ga.centroid.distance(gb.centroid))
                if 10.0 <= d <= 26.0:
                    info = _bloco_para_geom(ga)
                    if info is None:
                        continue
                    b, arq = info
                    jbox = (float(b["janela_minx"]), float(b["janela_miny"]), float(b["janela_maxx"]), float(b["janela_maxy"]))
                    mx = 0.5 * (ga.centroid.x + gb.centroid.x)
                    my = 0.5 * (ga.centroid.y + gb.centroid.y)
                    preds = aprov[aprov["court_id"].isin([aprov.iloc[i]["court_id"], aprov.iloc[j]["court_id"]])]
                    dest = diretorio_evidencias / "caso_3_quadras_adjacentes_clube.png"
                    _salvar_recorte_curado(
                        arq, jbox, (mx, my), dest,
                        titulo=f"Caso 3: Quadras adjacentes preservadas | {b['tile_id']}",
                        detalhes=(
                            f"IDs distintos: {aprov.iloc[i]['court_id']} & {aprov.iloc[j]['court_id']} "
                            f"(dist={d:.1f} m) | ORTO_RGB_2020"
                        ),
                        gdf_pred=preds,
                    )
                    galeria["quadras_adjacentes_clube"] = str(dest)
                    encontrou = True
                    break
            if encontrou:
                break

    # Caso 4: Omissao encontrada na auditoria cega (somente quando ha referencia_auditoria.gpkg)
    if ref is not None and not ref.empty:
        for _, row_ref in ref.iterrows():
            geom_ref = row_ref["geometry"]
            pareada = any(
                _mesma_quadra_fisica(geom_ref, gp, iou_minimo, dist_max_centroide_m)
                for gp in c_perm.geometry
            )
            if pareada:
                continue
            info = _bloco_para_geom(geom_ref)
            if info is None:
                continue
            b, arq = info
            jbox = (float(b["janela_minx"]), float(b["janela_miny"]), float(b["janela_maxx"]), float(b["janela_maxy"]))
            c = geom_ref.centroid
            preds = c_perm[c_perm.geometry.centroid.distance(c) <= 80.0]
            refs_loc = ref[ref.geometry.centroid.distance(c) <= 80.0]
            dest = diretorio_evidencias / "caso_4_omissao_auditoria.png"
            _salvar_recorte_curado(
                arq, jbox, (c.x, c.y), dest,
                titulo=f"Caso 4: Omissao (FN) identificada na auditoria | {b['tile_id']}",
                detalhes="Referencia cega em azul-ciano sem correspondente no inventario | ORTO_RGB_2020",
                gdf_pred=preds,
                gdf_ref=refs_loc,
            )
            galeria["omissao_auditoria"] = str(dest)
            break

    return galeria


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
        galeria = gerar_galeria_entrevista(
            cov=cov,
            courts=courts,
            diretorio_evidencias=diretorio_evidencias,
            ref=None,
            iou_minimo=iou_min,
            dist_max_centroide_m=dist_max,
        )
        relatorio = {
            "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "aguardando_referencia_anotada",
            "observacao": (
                "Arquivo referencia_auditoria.gpkg nao encontrado; geradas apenas evidencias visuais "
                "em blocos dev para preservar a anotacao cega da auditoria."
            ),
            "evidencias_geradas": evidencias_geradas,
            "galeria_entrevista": galeria,
        }
    else:
        ref = gpd.read_file(caminho_referencia).to_crs(crs_trabalho)
        galeria = gerar_galeria_entrevista(
            cov=cov,
            courts=courts,
            diretorio_evidencias=diretorio_evidencias,
            ref=ref,
            iou_minimo=iou_min,
            dist_max_centroide_m=dist_max,
        )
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
            "galeria_entrevista": galeria,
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
