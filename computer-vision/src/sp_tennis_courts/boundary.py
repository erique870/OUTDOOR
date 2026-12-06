"""Download, validacao e registro em manifesto da malha oficial de Sao Paulo."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import requests
from shapely.validation import make_valid

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.logging_utils import configurar_logger

URL_MALHA_IBGE_SP = (
    "https://servicodados.ibge.gov.br/api/v3/malhas/municipios/3550308"
    "?formato=application/vnd.geo+json&qualidade=maxima"
)


def calcular_sha256(caminho: Path) -> str:
    """Calcula o hash SHA-256 de um arquivo em blocos."""
    resumo = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(65536), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def baixar_malha_ibge(
    destino_raw: Path = PASTA_CV / "data/raw/sp_municipio_ibge_3550308_raw.geojson",
    url: str = URL_MALHA_IBGE_SP,
    timeout_s: int = 60,
) -> Path:
    """Baixa o GeoJSON oficial da malha municipal do IBGE para Sao Paulo."""
    destino_raw.parent.mkdir(parents=True, exist_ok=True)
    resposta = requests.get(url, timeout=timeout_s)
    resposta.raise_for_status()
    destino_raw.write_bytes(resposta.content)
    return destino_raw


def atualizar_manifesto(
    chave: str,
    registro: dict[str, Any],
    caminho_manifesto: Path = PASTA_CV / "data/manifest.json",
) -> Path:
    """Atualiza ou cria uma entrada no arquivo data/manifest.json."""
    caminho_manifesto.parent.mkdir(parents=True, exist_ok=True)
    if caminho_manifesto.exists():
        conteudo = json.loads(caminho_manifesto.read_text(encoding="utf-8"))
    else:
        conteudo = {}

    conteudo[chave] = registro
    caminho_manifesto.write_text(
        json.dumps(conteudo, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return caminho_manifesto


def processar_malha_municipal(
    caminho_raw: Path,
    destino_gpkg: Path = PASTA_CV / "data/raw/sp_municipio_31983.gpkg",
    caminho_config: Path = CAMINHO_CONFIG_PADRAO,
    caminho_manifesto: Path = PASTA_CV / "data/manifest.json",
    url_origem: str = URL_MALHA_IBGE_SP,
) -> dict[str, Any]:
    """Valida geometria, reprojeta para o CRS de trabalho e registra no manifesto."""
    definicoes = carregar_definicoes(caminho_config)
    crs_trabalho = definicoes["projeto"]["crs_trabalho"]
    codigo_ibge = definicoes["territorio"]["codigo_ibge"]

    gdf = gpd.read_file(caminho_raw)
    if gdf.empty:
        raise ValueError("A malha municipal carregada esta vazia.")

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    # Corrige eventuais auto-intersecoes antes da reprojecao
    gdf["geometry"] = gdf["geometry"].apply(lambda geom: geom if geom.is_valid else make_valid(geom))
    gdf_metrico = gdf.to_crs(crs_trabalho)
    gdf_metrico = gdf_metrico.dissolve().reset_index(drop=True)
    gdf_metrico["codigo_ibge"] = codigo_ibge

    area_km2 = float(gdf_metrico.geometry.area.sum() / 1_000_000.0)

    destino_gpkg.parent.mkdir(parents=True, exist_ok=True)
    gdf_metrico.to_file(destino_gpkg, driver="GPKG")

    registro = {
        "fonte": "IBGE Malhas API v3",
        "url": url_origem,
        "codigo_ibge": codigo_ibge,
        "data_aquisicao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "crs_trabalho": crs_trabalho,
        "area_km2": round(area_km2, 4),
        "sha256_raw": calcular_sha256(caminho_raw),
        "arquivo_raw": str(caminho_raw),
        "arquivo_processado": str(destino_gpkg),
    }
    atualizar_manifesto("malha_municipal", registro, caminho_manifesto=caminho_manifesto)
    return registro


def main() -> int:
    """Executa download, processamento e registro da malha municipal de Sao Paulo."""
    logger, _ = configurar_logger(nome="sp_tennis_courts.boundary")
    caminho_raw = PASTA_CV / "data/raw/sp_municipio_ibge_3550308_raw.geojson"

    logger.info("Baixando malha municipal oficial de Sao Paulo (IBGE 3550308)...")
    baixar_malha_ibge(destino_raw=caminho_raw)

    registro = processar_malha_municipal(caminho_raw=caminho_raw)
    logger.info(
        "Malha processada: area=%.2f km2, crs=%s, arquivo=%s",
        registro["area_km2"],
        registro["crs_trabalho"],
        registro["arquivo_processado"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
