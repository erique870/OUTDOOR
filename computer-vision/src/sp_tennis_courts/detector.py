"""Detector geometrico-visual de quadras de tenis e conversao pixel -> mapa (EPSG:31983)."""

import argparse
import json
import math
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import MultiPoint, Polygon, box

from sp_tennis_courts.config import PASTA_CV
from sp_tennis_courts.logging_utils import configurar_logger


def caixa_pixel_para_poligono(
    x1_px: float,
    y1_px: float,
    x2_px: float,
    y2_px: float,
    janela_bbox: tuple[float, float, float, float],
    largura_px: int,
    altura_px: int,
) -> Polygon:
    """Converte caixa em pixels (origem topo-esquerda) para poligono metrico EPSG:31983."""
    minx, miny, maxx, maxy = janela_bbox
    res_x = (maxx - minx) / float(largura_px)
    res_y = (maxy - miny) / float(altura_px)

    mapa_x1 = minx + x1_px * res_x
    mapa_x2 = minx + x2_px * res_x
    mapa_y_topo = maxy - y1_px * res_y
    mapa_y_base = maxy - y2_px * res_y
    return box(mapa_x1, mapa_y_base, mapa_x2, mapa_y_topo)


def poligono_pixel_para_mapa(
    poligono_px: Polygon,
    janela_bbox: tuple[float, float, float, float],
    largura_px: float,
    altura_px: float,
) -> Polygon:
    """Converte um poligono arbitrario em coordenadas de imagem para EPSG:31983."""
    minx, miny, maxx, maxy = janela_bbox
    res_x = (maxx - minx) / float(largura_px)
    res_y = (maxy - miny) / float(altura_px)
    coords_mapa = [(minx + float(x) * res_x, maxy - float(y) * res_y) for x, y in poligono_px.exterior.coords]
    return Polygon(coords_mapa)


def _componentes_conexos(
    mascara: np.ndarray,
) -> list[tuple[int, int, int, int, int, list[tuple[int, int]]]]:
    """Extrai componentes conexos (y1, x1, y2, x2, area_px, pontos_xy) em mascara 2D."""
    altura, largura = mascara.shape
    visitado = np.zeros_like(mascara, dtype=bool)
    componentes: list[tuple[int, int, int, int, int, list[tuple[int, int]]]] = []

    ys, xs = np.nonzero(mascara)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visitado[y0, x0]:
            continue
        fila = deque([(y0, x0)])
        visitado[y0, x0] = True
        min_y = max_y = y0
        min_x = max_x = x0
        pontos_xy: list[tuple[int, int]] = []

        while fila:
            cy, cx = fila.popleft()
            pontos_xy.append((cx, cy))
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx

            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < altura and 0 <= nx < largura and not visitado[ny, nx] and mascara[ny, nx]:
                    visitado[ny, nx] = True
                    fila.append((ny, nx))

        area = len(pontos_xy)
        if 150 <= area <= 8000:
            componentes.append((min_y, min_x, max_y + 1, max_x + 1, area, pontos_xy))

    return componentes


def _retangulo_minimo_rotacionado(
    pontos_xy: list[tuple[int, int]],
) -> tuple[Polygon, float, float] | None:
    """Calcula o retangulo envolvente minimo rotacionado e retorna (poligono, maior_m, menor_m)."""
    # Usa os 4 cantos dos pixels da borda aproximada via centros para preservar a largura real
    cantos: list[tuple[float, float]] = []
    for x, y in pontos_xy:
        cantos.append((float(x), float(y)))
        cantos.append((float(x + 1), float(y + 1)))

    mrr = MultiPoint(cantos).convex_hull.minimum_rotated_rectangle
    if mrr.geom_type != "Polygon":
        return None

    coords = list(mrr.exterior.coords)
    if len(coords) < 4:
        return None

    lado_a = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    lado_b = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
    maior = max(lado_a, lado_b)
    menor = min(lado_a, lado_b)
    if menor <= 0.0:
        return None
    return mrr, maior, menor


def _mascara_piso_quadra(arr_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gera mascaras binarias para pisos tipicos de quadra (saibro e quadra rapida), incluindo sombra."""
    r = arr_rgb[:, :, 0].astype(np.int16)
    g = arr_rgb[:, :, 1].astype(np.int16)
    b = arr_rgb[:, :, 2].astype(np.int16)

    # Saibro / terracota (inclui saibro sob sombra leve ou desbotado)
    saibro = (r - g >= 12) & (r - b >= 22) & (r >= 75) & (r <= 240) & (g >= 35)
    # Quadra rapida (verde, azul ou turquesa esportivo, incluindo sombra leve)
    verde_quadra = (g - r >= 7) & (g - b >= 4) & (g >= 50) & (g <= 220)
    azul_quadra = (b - r >= 12) & (b - g >= -8) & (b >= 60) & (b <= 235)

    piso = saibro | verde_quadra | azul_quadra
    return piso, saibro, (verde_quadra | azul_quadra)


def _gerar_fatias_retangulo(
    origem: np.ndarray,
    u_passo: np.ndarray,
    len_passo: float,
    u_comp: np.ndarray,
    len_comp: float,
    k: int,
    solidez_cluster: float,
) -> list[tuple[Polygon, float, float, float]]:
    """Fatia um retangulo ao longo de u_passo em k sub-retangulos."""
    largura_sub = len_passo / float(k)
    sub_mrrs: list[tuple[Polygon, float, float, float]] = []
    for idx in range(k):
        t0 = idx * largura_sub
        t1 = (idx + 1) * largura_sub
        c0 = origem + t0 * u_passo
        c1 = origem + len_comp * u_comp + t0 * u_passo
        c2 = origem + len_comp * u_comp + t1 * u_passo
        c3 = origem + t1 * u_passo
        poly = Polygon([tuple(c0), tuple(c1), tuple(c2), tuple(c3), tuple(c0)])
        sub_mrrs.append((poly, max(len_comp, largura_sub), min(len_comp, largura_sub), solidez_cluster))
    return sub_mrrs


def _linhas_na_costura(
    sub_mrrs: list[tuple[Polygon, float, float, float]],
    linhas_brancas: np.ndarray,
    fator_x: float,
    fator_y: float,
) -> float:
    """Mede densidade de linhas brancas nas fronteiras internas entre sub-retangulos."""
    if len(sub_mrrs) < 2:
        return 0.0
    h, w = linhas_brancas.shape
    soma = 0.0
    for idx in range(len(sub_mrrs) - 1):
        poly_a = sub_mrrs[idx][0]
        poly_b = sub_mrrs[idx + 1][0]
        borda = poly_a.boundary.intersection(poly_b.boundary)
        if borda.is_empty:
            continue
        bx, by = borda.centroid.x * fator_x, borda.centroid.y * fator_y
        x1 = max(0, int(round(bx)) - 2)
        x2 = min(w, int(round(bx)) + 3)
        y1 = max(0, int(round(by)) - 2)
        y2 = min(h, int(round(by)) + 3)
        if x2 > x1 and y2 > y1:
            soma += float(linhas_brancas[y1:y2, x1:x2].mean())
    return soma / float(len(sub_mrrs) - 1)


def _subdividir_cluster_contiguo(
    mrr_1m: Polygon,
    area_1m: int,
    linhas_brancas: np.ndarray | None = None,
    fator_x: float = 1.0,
    fator_y: float = 1.0,
) -> list[tuple[Polygon, float, float, float]]:
    """Subdivide clusters retangulares de multiplas quadras contiguas em unidades individuais."""
    area_mrr = float(mrr_1m.area)
    if area_mrr <= 0.0:
        return []

    solidez_cluster = float(area_1m) / area_mrr
    if solidez_cluster < 0.50:
        return []

    coords = list(mrr_1m.exterior.coords)
    p0 = np.array(coords[0], dtype=float)
    p1 = np.array(coords[1], dtype=float)
    p2 = np.array(coords[2], dtype=float)
    v_a = p1 - p0
    v_b = p2 - p1
    len_a = float(np.linalg.norm(v_a))
    len_b = float(np.linalg.norm(v_b))
    if len_a <= 0.0 or len_b <= 0.0:
        return []

    u_a, u_b = v_a / len_a, v_b / len_b
    opcoes: list[list[tuple[Polygon, float, float, float]]] = []

    # Hipotese A: k quadras lado a lado ao longo de u_a (comprimento ao longo de u_b)
    if 24.0 <= len_b <= 48.0 and 27.0 <= len_a <= 140.0:
        k_a = max(2, min(8, int(round(len_a / 18.0))))
        if 11.0 <= (len_a / float(k_a)) <= 24.0:
            opcoes.append(_gerar_fatias_retangulo(p0, u_a, len_a, u_b, len_b, k_a, solidez_cluster))

    # Hipotese B: k quadras lado a lado ao longo de u_b (comprimento ao longo de u_a)
    if 24.0 <= len_a <= 48.0 and 27.0 <= len_b <= 140.0:
        k_b = max(2, min(8, int(round(len_b / 18.0))))
        if 11.0 <= (len_b / float(k_b)) <= 24.0:
            opcoes.append(_gerar_fatias_retangulo(p0, u_b, len_b, u_a, len_a, k_b, solidez_cluster))

    if not opcoes:
        return []
    if len(opcoes) == 1 or linhas_brancas is None:
        return opcoes[0]

    return min(opcoes, key=lambda op: _linhas_na_costura(op, linhas_brancas, fator_x, fator_y))


def detectar_candidatos_em_imagem(
    caminho_imagem: Path,
    janela_bbox: tuple[float, float, float, float],
    nucleo_bbox: tuple[float, float, float, float],
    tile_id: str,
    usar_rotacionado: bool = True,
    subdividir_contiguos: bool = True,
) -> list[dict[str, Any]]:
    """Detecta candidatos a quadras de tenis (inclusive inclinadas) e filtra pelo nucleo."""
    with Image.open(caminho_imagem) as img:
        rgb = img.convert("RGB")
        largura_orig, altura_orig = rgb.size

        # Redimensiona para ~1.0 m/px para segmentacao rapida de componentes conexos
        largura_m = janela_bbox[2] - janela_bbox[0]
        altura_m = janela_bbox[3] - janela_bbox[1]
        escala_w = max(1, int(round(largura_m)))
        escala_h = max(1, int(round(altura_m)))

        img_1m = rgb.resize((escala_w, escala_h), Image.Resampling.BILINEAR)
        arr_1m = np.asarray(img_1m)
        piso_1m, saibro_1m, rapida_1m = _mascara_piso_quadra(arr_1m)

        # Fechamento morfologico leve para unir metades da quadra divididas pela rede/linhas
        mascara_pil = Image.fromarray((piso_1m * 255).astype(np.uint8), mode="L")
        mascara_fechada = mascara_pil.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
        mascara_bin = np.asarray(mascara_fechada) > 127

        componentes = _componentes_conexos(mascara_bin)
        if not componentes:
            return []

        # Prepara mapa de linhas brancas na resolucao original para pontuar candidatos
        gray_orig = rgb.convert("L")
        media_local = gray_orig.filter(ImageFilter.BoxBlur(5))
        arr_gray = np.asarray(gray_orig, dtype=np.int16)
        arr_local = np.asarray(media_local, dtype=np.int16)
        linhas_brancas = (arr_gray - arr_local >= 18) & (arr_gray >= 155)

    nucleo_poly = box(*nucleo_bbox)
    fator_x = largura_orig / float(escala_w)
    fator_y = altura_orig / float(escala_h)

    deteccoes: list[dict[str, Any]] = []
    for y1_1m, x1_1m, y2_1m, x2_1m, area_1m, pontos_xy in componentes:
        if usar_rotacionado:
            resultado_mrr = _retangulo_minimo_rotacionado(pontos_xy)
            if resultado_mrr is None:
                continue
            mrr_1m, maior, menor = resultado_mrr
            area_caixa_m = float(mrr_1m.area)
        else:
            largura_comp_m = float(x2_1m - x1_1m)
            altura_comp_m = float(y2_1m - y1_1m)
            maior = max(largura_comp_m, altura_comp_m)
            menor = max(1.0, min(largura_comp_m, altura_comp_m))
            mrr_1m = box(float(x1_1m), float(y1_1m), float(x2_1m), float(y2_1m))
            area_caixa_m = largura_comp_m * altura_comp_m

        razao = maior / menor
        solidez = float(area_1m) / area_caixa_m if area_caixa_m > 0 else 0.0

        eh_quadra_unica = (
            20.0 <= maior <= 48.0
            and 9.0 <= menor <= 26.0
            and 1.50 <= razao <= 2.95
            and 180.0 <= float(area_1m) <= 1050.0
            and solidez >= 0.55
        )
        if eh_quadra_unica:
            propostas_comp = [(mrr_1m, maior, menor, solidez)]
        elif (
            usar_rotacionado
            and subdividir_contiguos
            and (float(area_1m) > 1050.0 or menor > 26.0 or maior > 48.0)
        ):
            propostas_comp = _subdividir_cluster_contiguo(
                mrr_1m=mrr_1m,
                area_1m=area_1m,
                linhas_brancas=linhas_brancas,
                fator_x=fator_x,
                fator_y=fator_y,
            )
        else:
            continue

        for sub_mrr, sub_maior, sub_menor, sub_solidez in propostas_comp:
            sub_razao = sub_maior / sub_menor
            if not (20.0 <= sub_maior <= 48.0 and 9.0 <= sub_menor <= 26.0):
                continue
            if not (1.50 <= sub_razao <= 2.95):
                continue

            poly = poligono_pixel_para_mapa(
                poligono_px=sub_mrr,
                janela_bbox=janela_bbox,
                largura_px=escala_w,
                altura_px=escala_h,
            )

            # Regra de nucleo unico: so emite se o centroide pertencer ao nucleo deste bloco
            if not poly.centroid.within(nucleo_poly):
                continue

            b_minx, b_miny, b_maxx, b_maxy = sub_mrr.bounds
            x1_sub = max(0, int(math.floor(b_minx)))
            y1_sub = max(0, int(math.floor(b_miny)))
            x2_sub = min(escala_w, int(math.ceil(b_maxx)))
            y2_sub = min(escala_h, int(math.ceil(b_maxy)))

            x1_px = max(0, int(math.floor(b_minx * fator_x)))
            y1_px = max(0, int(math.floor(b_miny * fator_y)))
            x2_px = min(largura_orig, int(math.ceil(b_maxx * fator_x)))
            y2_px = min(altura_orig, int(math.ceil(b_maxy * fator_y)))

            recorte_linhas = linhas_brancas[y1_px:y2_px, x1_px:x2_px]
            if recorte_linhas.size == 0:
                continue

            # Mascara rotacionada no recorte para medir densidade de linhas apenas dentro da quadra
            mask_crop = Image.new("L", (x2_px - x1_px, y2_px - y1_px), 0)
            poly_crop = [(px * fator_x - x1_px, py * fator_y - y1_px) for px, py in sub_mrr.exterior.coords]
            ImageDraw.Draw(mask_crop).polygon(poly_crop, fill=1)
            arr_mask = np.asarray(mask_crop) > 0
            if not arr_mask.any():
                continue

            densidade_linhas = float(recorte_linhas[arr_mask].mean())
            if densidade_linhas < 0.008 or densidade_linhas > 0.35:
                continue

            votos_saibro = int(saibro_1m[y1_sub:y2_sub, x1_sub:x2_sub].sum())
            votos_rapida = int(rapida_1m[y1_sub:y2_sub, x1_sub:x2_sub].sum())
            tipo_piso = "saibro" if votos_saibro >= votos_rapida else "quadra_rapida"

            # Pontuacao heuristica combinando solidez, proximidade da razao ideal (~2.1) e linhas
            escore_razao = max(0.0, 1.0 - abs(sub_razao - 2.1) / 1.0)
            escore_linhas = min(1.0, densidade_linhas / 0.06)
            confianca = round(float(0.4 * sub_solidez + 0.35 * escore_razao + 0.25 * escore_linhas), 3)

            deteccoes.append(
                {
                    "tile_id": tile_id,
                    "tipo_piso": tipo_piso,
                    "area_m2": round(float(poly.area), 2),
                    "razao_aspecto": round(sub_razao, 3),
                    "densidade_linhas": round(densidade_linhas, 4),
                    "confianca": confianca,
                    "geometry": poly,
                }
            )

    return deteccoes


def rodar_detector_em_lote(
    caminho_coverage: Path = PASTA_CV / "outputs/coverage.gpkg",
    destino_gpkg: Path = PASTA_CV / "data/interim/deteccoes_brutas.gpkg",
    destino_resumo: Path = PASTA_CV / "outputs/detector_summary.json",
    usar_rotacionado: bool = True,
    subdividir_contiguos: bool = True,
) -> dict[str, Any]:
    """Executa o detector em todos os blocos validos listados em coverage.gpkg."""
    cov = gpd.read_file(caminho_coverage)
    validos = cov[cov["status_cobertura"].isin(["baixado", "em_cache"])].copy()

    todas_deteccoes: list[dict[str, Any]] = []
    for _, linha in validos.iterrows():
        raw_arq = str(linha.get("arquivo_tile") or "").strip()
        if not raw_arq:
            continue
        arquivo = Path(raw_arq)
        if not arquivo.is_file():
            continue
        janela_bbox = (
            float(linha["janela_minx"]),
            float(linha["janela_miny"]),
            float(linha["janela_maxx"]),
            float(linha["janela_maxy"]),
        )
        nucleo_bbox = (
            float(linha["nucleo_minx"]),
            float(linha["nucleo_miny"]),
            float(linha["nucleo_maxx"]),
            float(linha["nucleo_maxy"]),
        )
        todas_deteccoes.extend(
            detectar_candidatos_em_imagem(
                caminho_imagem=arquivo,
                janela_bbox=janela_bbox,
                nucleo_bbox=nucleo_bbox,
                tile_id=str(linha["tile_id"]),
                usar_rotacionado=usar_rotacionado,
                subdividir_contiguos=subdividir_contiguos,
            )
        )

    if todas_deteccoes:
        gdf_det = gpd.GeoDataFrame(todas_deteccoes, geometry="geometry", crs=cov.crs)
    else:
        gdf_det = gpd.GeoDataFrame(
            columns=["tile_id", "tipo_piso", "area_m2", "razao_aspecto", "densidade_linhas", "confianca", "geometry"],
            geometry="geometry",
            crs=cov.crs,
        )

    destino_gpkg.parent.mkdir(parents=True, exist_ok=True)
    gdf_det.to_file(destino_gpkg, driver="GPKG")

    resumo = {
        "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "blocos_processados": int(len(validos)),
        "total_deteccoes_brutas": int(len(gdf_det)),
        "por_tipo_piso": {str(k): int(v) for k, v in gdf_det["tipo_piso"].value_counts().to_dict().items()}
        if not gdf_det.empty
        else {},
        "arquivo_deteccoes": str(destino_gpkg),
    }

    destino_resumo.parent.mkdir(parents=True, exist_ok=True)
    destino_resumo.write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return resumo


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para execucao do detector visual-geometrico."""
    parser = argparse.ArgumentParser(description="Executa detector geometrico-visual nos blocos baixados.")
    parser.add_argument(
        "--coverage",
        type=Path,
        default=PASTA_CV / "outputs/coverage.gpkg",
        help="Caminho para coverage.gpkg com os blocos baixados.",
    )
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.detector")
    logger.info("Executando detector geometrico-visual a partir de: %s", args.coverage)
    resumo = rodar_detector_em_lote(caminho_coverage=args.coverage)
    logger.info(
        "Deteccao concluida: blocos=%d, deteccoes_brutas=%d, pisos=%s",
        resumo["blocos_processados"],
        resumo["total_deteccoes_brutas"],
        resumo["por_tipo_piso"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
