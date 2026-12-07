"""Detector neural v5: hotspots de linhas + CLIP ViT-B/32 + ProbeQuadraTenis treinado em dev."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import geopandas as gpd
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import Polygon, box

from sp_tennis_courts.config import PASTA_CV
from sp_tennis_courts.detector import (
    _componentes_conexos,
    _retangulo_minimo_rotacionado,
    _subdividir_cluster_contiguo,
    poligono_pixel_para_mapa,
)
from sp_tennis_courts.logging_utils import configurar_logger
from sp_tennis_courts.train_probe import (
    ProbeQuadraTenis,
    carregar_clip_local_ou_hub,
    extrair_embeddings_e_prompts,
)

CAMINHO_CHECKPOINT_V5 = PASTA_CV / "checkpoints/tennis_probe_v5.pt"


class PontuadorNeuralV5:
    """Combina embeddings CLIP ViT-B/32 (zero-shot) e ProbeQuadraTenis treinado em dev."""

    def __init__(self, caminho_checkpoint: Path = CAMINHO_CHECKPOINT_V5) -> None:
        if not caminho_checkpoint.is_file():
            raise FileNotFoundError(
                f"Checkpoint neural v5 nao encontrado: {caminho_checkpoint}. "
                "Execute primeiro: python -m sp_tennis_courts.train_probe"
            )
        ckpt = torch.load(caminho_checkpoint, map_location="cpu", weights_only=True)
        self.backbone_id = str(ckpt["modelo_backbone"])
        self.clip_model, self.clip_proc = carregar_clip_local_ou_hub(self.backbone_id)

        self.probe = ProbeQuadraTenis(
            dim_entrada=int(ckpt["dim_entrada"]),
            dim_oculta=int(ckpt["dim_oculta"]),
        )
        self.probe.load_state_dict(ckpt["state_dict"])
        self.probe.eval()

    def pontuar_janelas(self, imagens: list[Image.Image]) -> list[tuple[float, float, float]]:
        """Retorna lista de (score_combinado, prob_probe, prob_clip_zeroshot) para cada janela."""
        if not imagens:
            return []
        embeds, probs_clip = extrair_embeddings_e_prompts(imagens, self.clip_model, self.clip_proc)
        with torch.no_grad():
            probs_probe = torch.sigmoid(self.probe(torch.from_numpy(embeds))).cpu().numpy()

        resultados: list[tuple[float, float, float]] = []
        for p_probe, p_clip in zip(probs_probe.tolist(), probs_clip.tolist()):
            score = 0.65 * float(p_probe) + 0.35 * float(p_clip)
            resultados.append((round(score, 4), round(float(p_probe), 4), round(float(p_clip), 4)))
        return resultados


def _extrair_poligono_local(
    rgb: Image.Image,
    linhas_brancas: np.ndarray,
    janela_bbox: tuple[float, float, float, float],
    cx_m: float,
    cy_m: float,
    score_v5: float,
) -> list[tuple[Polygon, float, str]]:
    """Segmenta localmente a quadra ao redor de um pico neural (adaptativo a cor local)."""
    w_orig, h_orig = rgb.size
    j_minx, j_miny, j_maxx, j_maxy = janela_bbox
    res_x = (j_maxx - j_minx) / float(w_orig)
    res_y = (j_maxy - j_miny) / float(h_orig)

    # Recorte de 48 m x 48 m a 1.0 m/px ao redor do pico neural
    lado_m = 48.0
    meio = lado_m / 2.0
    r_minx = max(j_minx, cx_m - meio)
    r_maxx = min(j_maxx, cx_m + meio)
    r_miny = max(j_miny, cy_m - meio)
    r_maxy = min(j_maxy, cy_m + meio)

    ox1 = max(0, int(round((r_minx - j_minx) / res_x)))
    ox2 = min(w_orig, int(round((r_maxx - j_minx) / res_x)))
    oy1 = max(0, int(round((j_maxy - r_maxy) / res_y)))
    oy2 = min(h_orig, int(round((j_maxy - r_miny) / res_y)))
    if ox2 - ox1 < 16 or oy2 - oy1 < 16:
        return []

    sub_bbox = (
        j_minx + ox1 * res_x,
        j_maxy - oy2 * res_y,
        j_minx + ox2 * res_x,
        j_maxy - oy1 * res_y,
    )
    escala_w = max(8, int(round(sub_bbox[2] - sub_bbox[0])))
    escala_h = max(8, int(round(sub_bbox[3] - sub_bbox[1])))

    crop_1m = rgb.crop((ox1, oy1, ox2, oy2)).resize((escala_w, escala_h), Image.Resampling.BILINEAR)
    arr = np.asarray(crop_1m, dtype=np.float32)

    # Amostra patch central 10 m x 10 m para capturar a cor dominante do piso (qualquer cor/sombra)
    c_x0, c_x1 = max(0, escala_w // 2 - 5), min(escala_w, escala_w // 2 + 5)
    c_y0, c_y1 = max(0, escala_h // 2 - 5), min(escala_h, escala_h // 2 + 5)
    patch_centro = arr[c_y0:c_y1, c_x0:c_x1].reshape(-1, 3)
    cor_ref = np.median(patch_centro, axis=0)

    dist_cor = np.linalg.norm(arr - cor_ref, axis=2)
    mask_local = dist_cor <= 38.0

    # Fechamento morfologico leve para unir metades divididas por linhas/rede
    mask_pil = Image.fromarray((mask_local * 255).astype(np.uint8), mode="L")
    mask_fechada = np.asarray(mask_pil.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))) > 127

    componentes = _componentes_conexos(mask_fechada)
    fator_x = float(ox2 - ox1) / float(escala_w)
    fator_y = float(oy2 - oy1) / float(escala_h)
    sub_linhas = linhas_brancas[oy1:oy2, ox1:ox2]

    candidatos_locais: list[tuple[Polygon, float, str]] = []
    for y1_1m, x1_1m, y2_1m, x2_1m, area_1m, pts_xy in componentes:
        res_mrr = _retangulo_minimo_rotacionado(pts_xy)
        if res_mrr is None:
            continue
        mrr_1m, maior, menor = res_mrr
        area_caixa = float(mrr_1m.area)
        razao = maior / menor
        solidez = float(area_1m) / area_caixa if area_caixa > 0 else 0.0

        eh_unica = (
            18.0 <= maior <= 48.0
            and 8.5 <= menor <= 26.0
            and 1.45 <= razao <= 2.95
            and 160.0 <= float(area_1m) <= 1050.0
            and solidez >= 0.52
        )
        if eh_unica:
            subs = [(mrr_1m, maior, menor, solidez)]
        elif float(area_1m) > 1050.0 or menor > 26.0 or maior > 48.0:
            subs = _subdividir_cluster_contiguo(
                mrr_1m=mrr_1m,
                area_1m=area_1m,
                linhas_brancas=sub_linhas,
                fator_x=fator_x,
                fator_y=fator_y,
            )
        else:
            continue

        for sub_mrr, sub_maior, sub_menor, sub_solidez in subs:
            if not (18.0 <= sub_maior <= 48.0 and 8.5 <= sub_menor <= 26.0):
                continue
            sub_razao = sub_maior / sub_menor
            if not (1.45 <= sub_razao <= 2.95):
                continue

            poly_mapa = poligono_pixel_para_mapa(sub_mrr, sub_bbox, escala_w, escala_h)
            if math.hypot(poly_mapa.centroid.x - cx_m, poly_mapa.centroid.y - cy_m) > 18.0:
                continue

            b_minx, b_miny, b_maxx, b_maxy = sub_mrr.bounds
            x1_px = max(0, int(math.floor(b_minx * fator_x)))
            y1_px = max(0, int(math.floor(b_miny * fator_y)))
            x2_px = min(sub_linhas.shape[1], int(math.ceil(b_maxx * fator_x)))
            y2_px = min(sub_linhas.shape[0], int(math.ceil(b_maxy * fator_y)))
            rec_l = sub_linhas[y1_px:y2_px, x1_px:x2_px]
            if rec_l.size == 0:
                continue

            mask_crop = Image.new("L", (max(1, x2_px - x1_px), max(1, y2_px - y1_px)), 0)
            poly_crop = [(px * fator_x - x1_px, py * fator_y - y1_px) for px, py in sub_mrr.exterior.coords]
            ImageDraw.Draw(mask_crop).polygon(poly_crop, fill=1)
            arr_m = np.asarray(mask_crop) > 0
            if not arr_m.any():
                continue

            dens = float(rec_l[arr_m].mean())
            if dens < 0.005:
                continue

            tipo_piso = "saibro" if (cor_ref[0] - cor_ref[1] >= 12 and cor_ref[0] - cor_ref[2] >= 20) else "quadra_rapida"
            conf = round(float(0.6 * score_v5 + 0.4 * sub_solidez), 3)
            candidatos_locais.append((poly_mapa, conf, tipo_piso))

    # Fallback para pico neural forte sob sombra severa: refina centro pela densidade de linhas
    if not candidatos_locais and score_v5 >= 0.72:
        ys_l, xs_l = np.nonzero(sub_linhas)
        if xs_l.size >= 20:
            res_sub_x = (sub_bbox[2] - sub_bbox[0]) / float(max(1, sub_linhas.shape[1]))
            res_sub_y = (sub_bbox[3] - sub_bbox[1]) / float(max(1, sub_linhas.shape[0]))
            rx = sub_bbox[0] + float(np.median(xs_l)) * res_sub_x
            ry = sub_bbox[3] - float(np.median(ys_l)) * res_sub_y
            cx_ref, cy_ref = 0.5 * (cx_m + rx), 0.5 * (cy_m + ry)
        else:
            cx_ref, cy_ref = cx_m, cy_m
        poly_fb = box(cx_ref - 12.0, cy_ref - 12.0, cx_ref + 12.0, cy_ref + 12.0)
        tipo_fb = "saibro" if (cor_ref[0] - cor_ref[1] >= 12 and cor_ref[0] - cor_ref[2] >= 20) else "quadra_rapida"
        candidatos_locais.append((poly_fb, round(float(score_v5), 3), tipo_fb))

    return candidatos_locais


def detectar_candidatos_v5_em_imagem(
    caminho_imagem: Path,
    janela_bbox: tuple[float, float, float, float],
    nucleo_bbox: tuple[float, float, float, float],
    tile_id: str,
    fn_pontuar_janelas: Callable[[list[Image.Image]], list[tuple[float, float, float]]],
    passo_m: float = 26.0,
    lado_janela_m: float = 56.0,
    limiar_score: float = 0.56,
    limiar_probe: float = 0.50,
    limiar_densidade_hotspot: float = 0.009,
) -> list[dict[str, Any]]:
    """Detecta quadras com varredura agnostica a cor + pontuador neural v5 + refinamento local."""
    with Image.open(caminho_imagem) as img_raw:
        rgb = img_raw.convert("RGB")
        w, h = rgb.size
        j_minx, j_miny, j_maxx, j_maxy = janela_bbox
        n_minx, n_miny, n_maxx, n_maxy = nucleo_bbox
        res_x = (j_maxx - j_minx) / float(w)
        res_y = (j_maxy - j_miny) / float(h)

        # Mapa integral rapido de linhas/bordas claras em 0.5 m/px
        escala_05_w = max(1, int(round((j_maxx - j_minx) * 2.0)))
        escala_05_h = max(1, int(round((j_maxy - j_miny) * 2.0)))
        img_05 = rgb.resize((escala_05_w, escala_05_h), Image.Resampling.BILINEAR).convert("L")
        med_05 = img_05.filter(ImageFilter.BoxBlur(4))
        a_g = np.asarray(img_05, dtype=np.int16)
        a_m = np.asarray(med_05, dtype=np.int16)
        linhas_05 = ((a_g - a_m >= 12) & (a_g >= 130)).astype(np.int32)
        integ = np.pad(linhas_05, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)

        # Mapa de linhas na resolucao original para validacao fina dos poligonos
        gray_orig = rgb.convert("L")
        med_orig = gray_orig.filter(ImageFilter.BoxBlur(5))
        arr_go = np.asarray(gray_orig, dtype=np.int16)
        arr_mo = np.asarray(med_orig, dtype=np.int16)
        linhas_orig = (arr_go - arr_mo >= 15) & (arr_go >= 140)

        meio_j = lado_janela_m / 2.0
        janelas: list[Image.Image] = []
        centros: list[tuple[float, float]] = []

        for cy_m in np.arange(n_miny + passo_m / 2.0, n_maxy - passo_m / 2.0 + 0.1, passo_m):
            for cx_m in np.arange(n_minx + passo_m / 2.0, n_maxx - passo_m / 2.0 + 0.1, passo_m):
                px_c = int(round((cx_m - j_minx) * 2.0))
                py_c = int(round((j_maxy - cy_m) * 2.0))
                x1_i, x2_i = max(0, px_c - 36), min(escala_05_w, px_c + 36)
                y1_i, y2_i = max(0, py_c - 36), min(escala_05_h, py_c + 36)
                area_i = max(1, (x2_i - x1_i) * (y2_i - y1_i))
                dens_h = float(integ[y2_i, x2_i] - integ[y1_i, x2_i] - integ[y2_i, x1_i] + integ[y1_i, x1_i]) / area_i
                if dens_h < limiar_densidade_hotspot:
                    continue

                ox1 = max(0, int(round((cx_m - meio_j - j_minx) / res_x)))
                ox2 = min(w, int(round((cx_m + meio_j - j_minx) / res_x)))
                oy1 = max(0, int(round((j_maxy - (cy_m + meio_j)) / res_y)))
                oy2 = min(h, int(round((j_maxy - (cy_m - meio_j)) / res_y)))
                if ox2 <= ox1 or oy2 <= oy1:
                    continue
                janelas.append(rgb.crop((ox1, oy1, ox2, oy2)))
                centros.append((float(cx_m), float(cy_m)))

        if not janelas:
            return []

        escores = fn_pontuar_janelas(janelas)
        nucleo_poly = box(*nucleo_bbox)

        # Ordena picos positivos por escore decrescente e extrai poligonos locais
        positivos = sorted(
            [(sc, pp, pc, cx, cy) for (sc, pp, pc), (cx, cy) in zip(escores, centros) if sc >= limiar_score and pp >= limiar_probe],
            key=lambda item: item[0],
            reverse=True,
        )

        deteccoes_brutas: list[dict[str, Any]] = []
        for sc, pp, pc, cx_m, cy_m in positivos:
            locais = _extrair_poligono_local(rgb, linhas_orig, janela_bbox, cx_m, cy_m, sc)
            for poly_mapa, conf, tipo_piso in locais:
                if not poly_mapa.centroid.within(nucleo_poly):
                    continue
                # Evita duplicacao dentro do mesmo bloco entre janelas vizinhas (preservando contiguas >= 10 m)
                if any(poly_mapa.centroid.distance(d["geometry"].centroid) <= 8.0 for d in deteccoes_brutas):
                    continue
                deteccoes_brutas.append(
                    {
                        "tile_id": tile_id,
                        "tipo_piso": tipo_piso,
                        "area_m2": round(float(poly_mapa.area), 2),
                        "confianca": conf,
                        "score_probe_v5": pp,
                        "prob_clip_v5": pc,
                        "geometry": poly_mapa,
                    }
                )

    return deteccoes_brutas


def rodar_detector_v5_em_lote(
    caminho_coverage: Path = PASTA_CV / "outputs/coverage.gpkg",
    destino_gpkg: Path = PASTA_CV / "data/interim/deteccoes_brutas.gpkg",
    destino_resumo: Path = PASTA_CV / "outputs/detector_summary.json",
    caminho_checkpoint: Path = CAMINHO_CHECKPOINT_V5,
    fn_pontuar_janelas: Callable[[list[Image.Image]], list[tuple[float, float, float]]] | None = None,
) -> dict[str, Any]:
    """Executa o detector neural v5 em todos os blocos validos listados em coverage.gpkg."""
    cov = gpd.read_file(caminho_coverage)
    validos = cov[cov["status_cobertura"].isin(["baixado", "em_cache"])].copy()

    if fn_pontuar_janelas is None:
        pontuador = PontuadorNeuralV5(caminho_checkpoint=caminho_checkpoint)
        fn_pontuar_janelas = pontuador.pontuar_janelas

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
            detectar_candidatos_v5_em_imagem(
                caminho_imagem=arquivo,
                janela_bbox=janela_bbox,
                nucleo_bbox=nucleo_bbox,
                tile_id=str(linha["tile_id"]),
                fn_pontuar_janelas=fn_pontuar_janelas,
            )
        )

    if todas_deteccoes:
        gdf_det = gpd.GeoDataFrame(todas_deteccoes, geometry="geometry", crs=cov.crs)
    else:
        gdf_det = gpd.GeoDataFrame(
            columns=["tile_id", "tipo_piso", "area_m2", "confianca", "score_probe_v5", "prob_clip_v5", "geometry"],
            geometry="geometry",
            crs=cov.crs,
        )

    destino_gpkg.parent.mkdir(parents=True, exist_ok=True)
    gdf_det.to_file(destino_gpkg, driver="GPKG")

    resumo = {
        "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "versao_detector": "v5_neural_probe_clip",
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
    """Ponto de entrada CLI para execucao do detector neural v5."""
    parser = argparse.ArgumentParser(description="Executa detector neural v5 nos blocos baixados.")
    parser.add_argument(
        "--coverage",
        type=Path,
        default=PASTA_CV / "outputs/coverage.gpkg",
        help="Caminho para coverage.gpkg com os blocos baixados.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CAMINHO_CHECKPOINT_V5,
        help="Caminho para o checkpoint PyTorch do ProbeQuadraTenis.",
    )
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.neural_detector")
    logger.info("Executando detector neural v5 (%s)...", args.checkpoint)
    resumo = rodar_detector_v5_em_lote(caminho_coverage=args.coverage, caminho_checkpoint=args.checkpoint)
    logger.info(
        "Deteccao v5 concluida: blocos=%d, deteccoes_brutas=%d, pisos=%s",
        resumo["blocos_processados"],
        resumo["total_deteccoes_brutas"],
        resumo["por_tipo_piso"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
