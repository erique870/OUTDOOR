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
        if 150 <= area <= 2500:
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
    """Gera mascaras binarias para pisos tipicos de quadra (saibro e quadra rapida)."""
    r = arr_rgb[:, :, 0].astype(np.int16)
    g = arr_rgb[:, :, 1].astype(np.int16)
    b = arr_rgb[:, :, 2].astype(np.int16)

    # Saibro / terracota: vermelho dominante sobre verde e azul, evitando telhados muito escuros
    saibro = (r - g >= 18) & (r - b >= 30) & (r >= 95) & (r <= 235) & (g >= 45)
    # Quadra rapida (verde ou azul esportivo)
    verde_quadra = (g - r >= 10) & (g - b >= 5) & (g >= 65) & (g <= 215)
    azul_quadra = (b - r >= 18) & (g - r >= 5) & (b >= 80) & (b <= 235)

    piso = saibro | verde_quadra | azul_quadra
    return piso, saibro, (verde_quadra | azul_quadra)


def detectar_candidatos_em_imagem(
    caminho_imagem: Path,
    janela_bbox: tuple[float, float, float, float],
    nucleo_bbox: tuple[float, float, float, float],
    tile_id: str,
    usar_rotacionado: bool = True,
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

        # Filtros geometricos compativeis com uma quadra de tenis (23.77 x 10.97 m + recuo)
        if not (20.0 <= maior <= 48.0 and 9.0 <= menor <= 26.0):
            continue
        if not (1.50 <= razao <= 2.95):
            continue
        if not (180.0 <= float(area_1m) <= 1050.0):
            continue
        if solidez < 0.55:
            continue

        poly = poligono_pixel_para_mapa(
            poligono_px=mrr_1m,
            janela_bbox=janela_bbox,
            largura_px=escala_w,
            altura_px=escala_h,
        )

        # Regra de nucleo unico: so emite se o centroide pertencer ao nucleo deste bloco
        if not poly.centroid.within(nucleo_poly):
            continue

        x1_px = max(0, int(math.floor(x1_1m * fator_x)))
        y1_px = max(0, int(math.floor(y1_1m * fator_y)))
        x2_px = min(largura_orig, int(math.ceil(x2_1m * fator_x)))
        y2_px = min(altura_orig, int(math.ceil(y2_1m * fator_y)))

        recorte_linhas = linhas_brancas[y1_px:y2_px, x1_px:x2_px]
        if recorte_linhas.size == 0:
            continue

        # Mascara rotacionada no recorte para medir densidade de linhas apenas dentro da quadra
        mask_crop = Image.new("L", (x2_px - x1_px, y2_px - y1_px), 0)
        poly_crop = [(px * fator_x - x1_px, py * fator_y - y1_px) for px, py in mrr_1m.exterior.coords]
        ImageDraw.Draw(mask_crop).polygon(poly_crop, fill=1)
        arr_mask = np.asarray(mask_crop) > 0
        if not arr_mask.any():
            continue

        densidade_linhas = float(recorte_linhas[arr_mask].mean())
        if densidade_linhas < 0.008 or densidade_linhas > 0.35:
            continue

        votos_saibro = int(saibro_1m[y1_1m:y2_1m, x1_1m:x2_1m].sum())
        votos_rapida = int(rapida_1m[y1_1m:y2_1m, x1_1m:x2_1m].sum())
        tipo_piso = "saibro" if votos_saibro >= votos_rapida else "quadra_rapida"

        # Pontuacao heuristica combinando solidez, proximidade da razao ideal (~2.1) e linhas
        escore_razao = max(0.0, 1.0 - abs(razao - 2.1) / 1.0)
        escore_linhas = min(1.0, densidade_linhas / 0.06)
        confianca = round(float(0.4 * solidez + 0.35 * escore_razao + 0.25 * escore_linhas), 3)

        deteccoes.append(
            {
                "tile_id": tile_id,
                "tipo_piso": tipo_piso,
                "area_m2": round(float(poly.area), 2),
                "razao_aspecto": round(razao, 3),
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
