"""Cliente WMS para ortofotos do GeoSampa e execucao do piloto de viabilidade."""

import argparse
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image
from pyproj import Transformer

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.logging_utils import configurar_logger

URL_WMS_GEOSAMPA_RASTER = "http://raster.geosampa.prefeitura.sp.gov.br/geoserver/wms"
CAMADA_ORTO_2020 = "geoportal:ORTO_RGB_2020"

# Tres pontos piloto em Sao Paulo: clube com quadras contiguas, bairro residencial e baixa densidade
AMOSTRAS_PILOTO_PADRAO: tuple[dict[str, Any], ...] = (
    {
        "id": "clube_pinheiros",
        "descricao": "Clube com quadras contiguas (Pinheiros)",
        "lon": -46.6889,
        "lat": -23.5724,
    },
    {
        "id": "bairro_residencial",
        "descricao": "Bairro residencial arborizado (Alto de Pinheiros)",
        "lon": -46.7050,
        "lat": -23.5530,
    },
    {
        "id": "baixa_densidade",
        "descricao": "Area de baixa densidade / sul (Parelheiros)",
        "lon": -46.7270,
        "lat": -23.8250,
    },
)


def calcular_bbox_e_dimensoes(
    centro_x: float,
    centro_y: float,
    tamanho_lado_m: float,
    resolucao_m_px: float,
) -> tuple[tuple[float, float, float, float], int, int]:
    """Calcula bounding box metrica centrada e dimensoes em pixels para a resolucao alvo."""
    if tamanho_lado_m <= 0 or resolucao_m_px <= 0:
        raise ValueError("tamanho_lado_m e resolucao_m_px devem ser positivos.")

    meio = tamanho_lado_m / 2.0
    bbox = (centro_x - meio, centro_y - meio, centro_x + meio, centro_y + meio)
    pixels = max(1, int(round(tamanho_lado_m / resolucao_m_px)))
    return bbox, pixels, pixels


def montar_parametros_wms(
    bbox: tuple[float, float, float, float],
    largura_px: int,
    altura_px: int,
    camada: str = CAMADA_ORTO_2020,
    srs: str = "EPSG:31983",
    formato: str = "image/png",
) -> dict[str, str]:
    """Monta parametros WMS 1.1.1 (ordem de eixos X,Y garantida)."""
    minx, miny, maxx, maxy = bbox
    return {
        "SERVICE": "WMS",
        "VERSION": "1.1.1",
        "REQUEST": "GetMap",
        "LAYERS": camada,
        "STYLES": "",
        "SRS": srs,
        "BBOX": f"{minx:.3f},{miny:.3f},{maxx:.3f},{maxy:.3f}",
        "WIDTH": str(largura_px),
        "HEIGHT": str(altura_px),
        "FORMAT": formato,
    }


def validar_imagem_bytes(conteudo: bytes) -> tuple[bool, tuple[int, int], float]:
    """Valida se os bytes formam uma imagem nao vazia e retorna (valida, tamanho, desvio_padrao)."""
    try:
        with Image.open(io.BytesIO(conteudo)) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32)
            desvio = float(arr.std())
            return desvio > 1.0, rgb.size, round(desvio, 3)
    except Exception:
        return False, (0, 0), 0.0


def baixar_recorte_wms(
    bbox: tuple[float, float, float, float],
    largura_px: int,
    altura_px: int,
    destino: Path,
    url_wms: str = URL_WMS_GEOSAMPA_RASTER,
    camada: str = CAMADA_ORTO_2020,
    srs: str = "EPSG:31983",
    timeout_s: int = 60,
) -> tuple[float, int, bool, tuple[int, int]]:
    """Baixa um recorte PNG via WMS GetMap e mede latencia, tamanho e validade."""
    params = montar_parametros_wms(
        bbox=bbox,
        largura_px=largura_px,
        altura_px=altura_px,
        camada=camada,
        srs=srs,
    )
    inicio = time.perf_counter()
    resposta = requests.get(url_wms, params=params, timeout=timeout_s)
    latencia_s = time.perf_counter() - inicio
    resposta.raise_for_status()

    tipo_conteudo = resposta.headers.get("Content-Type", "")
    if "image" not in tipo_conteudo.lower():
        raise RuntimeError(f"Resposta WMS nao e imagem ({tipo_conteudo}): {resposta.text[:200]}")

    valida, dimensoes, _ = validar_imagem_bytes(resposta.content)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(resposta.content)

    return round(latencia_s, 3), len(resposta.content), valida, dimensoes


def executar_piloto(
    tamanho_lado_m: float = 250.0,
    resolucao_m_px: float = 0.25,
    diretorio_saida: Path = PASTA_CV / "data/interim/piloto",
    caminho_relatorio: Path = PASTA_CV / "report/piloto_fontes.json",
    caminho_config: Path = CAMINHO_CONFIG_PADRAO,
) -> dict[str, Any]:
    """Executa o piloto de acesso nas 3 amostras de Sao Paulo e registra orcamento."""
    definicoes = carregar_definicoes(caminho_config)
    crs_trabalho = definicoes["projeto"]["crs_trabalho"]
    transformador = Transformer.from_crs("EPSG:4326", crs_trabalho, always_xy=True)

    resultados_amostras: list[dict[str, Any]] = []
    for amostra in AMOSTRAS_PILOTO_PADRAO:
        cx, cy = transformador.transform(amostra["lon"], amostra["lat"])
        bbox, largura, altura = calcular_bbox_e_dimensoes(cx, cy, tamanho_lado_m, resolucao_m_px)
        arquivo_png = diretorio_saida / f"{amostra['id']}.png"

        latencia_s, tamanho_bytes, valida, dimensoes = baixar_recorte_wms(
            bbox=bbox,
            largura_px=largura,
            altura_px=altura,
            destino=arquivo_png,
            srs=crs_trabalho,
        )
        resultados_amostras.append(
            {
                "id": amostra["id"],
                "descricao": amostra["descricao"],
                "centro_wgs84": [amostra["lon"], amostra["lat"]],
                "bbox_31983": [round(v, 2) for v in bbox],
                "dimensoes_px": list(dimensoes),
                "latencia_s": latencia_s,
                "tamanho_mb": round(tamanho_bytes / (1024 * 1024), 4),
                "imagem_valida": valida,
                "arquivo": str(arquivo_png),
            }
        )

    media_mb = float(np.mean([a["tamanho_mb"] for a in resultados_amostras]))
    media_latencia_s = float(np.mean([a["latencia_s"] for a in resultados_amostras]))

    relatorio = {
        "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fonte": "GeoSampa WMS Raster",
        "endpoint_wms": URL_WMS_GEOSAMPA_RASTER,
        "camada": CAMADA_ORTO_2020,
        "tipo_sensor": "aereo (ortofoto 2020, 0.10m urbana / 0.20m rural)",
        "crs": crs_trabalho,
        "parametros_piloto": {
            "tamanho_lado_m": tamanho_lado_m,
            "resolucao_m_px": resolucao_m_px,
        },
        "amostras": resultados_amostras,
        "resumo_medido": {
            "todas_validas": all(a["imagem_valida"] for a in resultados_amostras),
            "media_tamanho_mb": round(media_mb, 4),
            "media_latencia_s": round(media_latencia_s, 3),
        },
    }

    caminho_relatorio.parent.mkdir(parents=True, exist_ok=True)
    caminho_relatorio.write_text(json.dumps(relatorio, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return relatorio


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para consulta de imagens e piloto do GeoSampa."""
    parser = argparse.ArgumentParser(description="Cliente WMS do GeoSampa e piloto de viabilidade.")
    parser.add_argument("--piloto", action="store_true", help="Executa o piloto nas 3 amostras de SP.")
    parser.add_argument("--lado-m", type=float, default=250.0, help="Lado do recorte piloto em metros.")
    parser.add_argument("--resolucao", type=float, default=0.25, help="Resolucao em metros por pixel.")
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.imagery")
    if not args.piloto:
        parser.print_help()
        return 0

    logger.info("Iniciando piloto de acesso WMS GeoSampa (%s)...", CAMADA_ORTO_2020)
    relatorio = executar_piloto(tamanho_lado_m=args.lado_m, resolucao_m_px=args.resolucao)
    logger.info(
        "Piloto concluido: validas=%s, media_mb=%.4f MB, media_latencia=%.3fs",
        relatorio["resumo_medido"]["todas_validas"],
        relatorio["resumo_medido"]["media_tamanho_mb"],
        relatorio["resumo_medido"]["media_latencia_s"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
