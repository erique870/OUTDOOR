"""Extracao e classificacao preliminar de quadras de tenis no OpenStreetMap (OSM)."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import requests
from shapely.geometry import LineString, Point, Polygon

from sp_tennis_courts.boundary import atualizar_manifesto, calcular_sha256
from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.logging_utils import configurar_logger

URLS_OVERPASS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
VALORES_AFIRMATIVOS = {"yes", "true", "1", "partial"}
VALORES_NEGATIVOS = {"no", "false", "0"}


def classificar_cobertura_osm(tags: dict[str, Any]) -> str:
    """Classifica o status de cobertura a partir das tags OSM preservadas."""
    covered = str(tags.get("covered", "")).strip().lower()
    indoor = str(tags.get("indoor", "")).strip().lower()
    roof = str(tags.get("roof", "")).strip().lower()
    building = str(tags.get("building", "")).strip().lower()

    if (
        covered in VALORES_AFIRMATIVOS
        or indoor in VALORES_AFIRMATIVOS
        or roof in VALORES_AFIRMATIVOS
        or (building and building not in VALORES_NEGATIVOS)
    ):
        return "coberta_excluida"

    if covered in VALORES_NEGATIVOS or indoor in VALORES_NEGATIVOS:
        return "descoberta_provavel"

    # Ausencia de tag de cobertura implica informacao desconhecida (nao assumir descoberta)
    return "cobertura_desconhecida"


def construir_consulta_overpass(bbox_wgs84: tuple[float, float, float, float]) -> str:
    """Constroi consulta Overpass QL para quadras de tenis na bounding box (minx, miny, maxx, maxy)."""
    minx, miny, maxx, maxy = bbox_wgs84
    caixa = f"{miny:.6f},{minx:.6f},{maxy:.6f},{maxx:.6f}"
    return (
        "[out:json][timeout:120];\n"
        "(\n"
        f'  node["leisure"="pitch"]["sport"~"tennis"]({caixa});\n'
        f'  way["leisure"="pitch"]["sport"~"tennis"]({caixa});\n'
        f'  relation["leisure"="pitch"]["sport"~"tennis"]({caixa});\n'
        ");\n"
        "out center geom tags;\n"
    )


def consultar_overpass(
    consulta: str,
    destino_raw: Path = PASTA_CV / "data/raw/osm_tennis_sp_raw.json",
    urls: tuple[str, ...] = URLS_OVERPASS,
    timeout_s: int = 150,
    tentativas_por_url: int = 2,
) -> Path:
    """Executa a consulta na Overpass API com retentativas e fallback, salvando o JSON bruto."""
    destino_raw.parent.mkdir(parents=True, exist_ok=True)
    cabecalhos = {
        "User-Agent": "sp-tennis-courts/0.1.0 (projeto academico CloudWalk IMPA Tech)",
        "Accept": "application/json",
    }
    ultimo_erro: Exception | None = None

    for url in urls:
        for tentativa in range(1, tentativas_por_url + 1):
            try:
                resposta = requests.post(url, data={"data": consulta}, headers=cabecalhos, timeout=timeout_s)
                if resposta.status_code in {429, 502, 503, 504}:
                    raise requests.HTTPError(
                        f"Status transitorio {resposta.status_code} em {url}",
                        response=resposta,
                    )
                resposta.raise_for_status()
                destino_raw.write_bytes(resposta.content)
                return destino_raw
            except requests.RequestException as exc:
                ultimo_erro = exc
                if tentativa < tentativas_por_url:
                    time.sleep(2 * tentativa)

    raise RuntimeError(f"Falha ao consultar Overpass API em todas as URLs: {ultimo_erro}") from ultimo_erro


def _elemento_para_geometria(elemento: dict[str, Any]) -> tuple[Any, str] | tuple[None, None]:
    """Converte um elemento Overpass em geometria Shapely (EPSG:4326) e tipo."""
    tipo = elemento.get("type")
    if tipo == "node" and "lon" in elemento and "lat" in elemento:
        return Point(float(elemento["lon"]), float(elemento["lat"])), "ponto"

    coords_geom = elemento.get("geometry")
    if isinstance(coords_geom, list) and len(coords_geom) >= 2:
        pontos = [(float(pt["lon"]), float(pt["lat"])) for pt in coords_geom if "lon" in pt and "lat" in pt]
        if len(pontos) >= 4 and pontos[0] == pontos[-1]:
            return Polygon(pontos), "poligono"
        if len(pontos) >= 2:
            return LineString(pontos), "linha"

    centro = elemento.get("center")
    if isinstance(centro, dict) and "lon" in centro and "lat" in centro:
        return Point(float(centro["lon"]), float(centro["lat"])), "ponto"

    return None, None


def processar_resposta_overpass(
    caminho_raw: Path,
    caminho_malha: Path = PASTA_CV / "data/raw/sp_municipio_31983.gpkg",
    destino_geojson: Path = PASTA_CV / "data/interim/osm_tennis_sp.geojson",
    destino_resumo: Path = PASTA_CV / "outputs/osm_baseline_summary.json",
    caminho_config: Path = CAMINHO_CONFIG_PADRAO,
    caminho_manifesto: Path = PASTA_CV / "data/manifest.json",
) -> dict[str, Any]:
    """Filtra elementos OSM pelo centroide no municipio e gera GeoJSON + resumo."""
    definicoes = carregar_definicoes(caminho_config)
    crs_trabalho = definicoes["projeto"]["crs_trabalho"]
    crs_saida = definicoes["projeto"]["crs_saida"]

    dados_raw = json.loads(caminho_raw.read_text(encoding="utf-8"))
    elementos = dados_raw.get("elements", [])

    registros: list[dict[str, Any]] = []
    for elem in elementos:
        geom, tipo_geom = _elemento_para_geometria(elem)
        if geom is None:
            continue
        tags = elem.get("tags", {})
        registros.append(
            {
                "osm_id": f"{elem.get('type')}/{elem.get('id')}",
                "osm_type": elem.get("type"),
                "tipo_geometria": tipo_geom,
                "name": tags.get("name"),
                "sport": tags.get("sport"),
                "surface": tags.get("surface"),
                "covered": tags.get("covered"),
                "indoor": tags.get("indoor"),
                "roof": tags.get("roof"),
                "access": tags.get("access"),
                "status_cobertura": classificar_cobertura_osm(tags),
                "geometry": geom,
            }
        )

    if registros:
        gdf_osm = gpd.GeoDataFrame(registros, geometry="geometry", crs="EPSG:4326").to_crs(crs_trabalho)
    else:
        gdf_osm = gpd.GeoDataFrame(
            columns=[
                "osm_id",
                "osm_type",
                "tipo_geometria",
                "name",
                "sport",
                "surface",
                "covered",
                "indoor",
                "roof",
                "access",
                "status_cobertura",
                "geometry",
            ],
            geometry="geometry",
            crs=crs_trabalho,
        )

    malha = gpd.read_file(caminho_malha).to_crs(crs_trabalho)
    poligono_sp = malha.geometry.union_all()

    # Aplica regra oficial de divisa: centroide dentro do municipio
    if not gdf_osm.empty:
        centroides = gdf_osm.geometry.centroid
        gdf_sp = gdf_osm[centroides.within(poligono_sp)].copy()
        gdf_sp["area_m2"] = gdf_sp.geometry.area.round(2)
    else:
        gdf_sp = gdf_osm.copy()
        gdf_sp["area_m2"] = []

    destino_geojson.parent.mkdir(parents=True, exist_ok=True)
    gdf_sp.to_crs(crs_saida).to_file(destino_geojson, driver="GeoJSON")

    contagem_cobertura = gdf_sp["status_cobertura"].value_counts().to_dict() if not gdf_sp.empty else {}
    contagem_geom = gdf_sp["tipo_geometria"].value_counts().to_dict() if not gdf_sp.empty else {}

    resumo = {
        "fonte": "OpenStreetMap Overpass API",
        "data_aquisicao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_elementos_bbox": len(elementos),
        "total_dentro_sp": int(len(gdf_sp)),
        "por_status_cobertura": {str(k): int(v) for k, v in contagem_cobertura.items()},
        "por_tipo_geometria": {str(k): int(v) for k, v in contagem_geom.items()},
        "arquivo_geojson": str(destino_geojson),
    }

    destino_resumo.parent.mkdir(parents=True, exist_ok=True)
    destino_resumo.write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    atualizar_manifesto(
        "osm_baseline",
        {
            **resumo,
            "sha256_raw": calcular_sha256(caminho_raw),
            "arquivo_raw": str(caminho_raw),
        },
        caminho_manifesto=caminho_manifesto,
    )
    return resumo


def main(argv: list[str] | None = None) -> int:
    """Executa consulta Overpass (ou reutiliza cache local) e gera linha de base OSM."""
    parser = argparse.ArgumentParser(description="Extrai linha de base de quadras de tenis no OSM.")
    parser.add_argument(
        "--atualizar",
        action="store_true",
        help="Forca nova consulta na Overpass API mesmo se o JSON bruto ja existir em cache.",
    )
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.osm_baseline")
    caminho_malha = PASTA_CV / "data/raw/sp_municipio_31983.gpkg"
    if not caminho_malha.exists():
        raise FileNotFoundError(
            "Malha municipal nao encontrada. Execute primeiro: python -m sp_tennis_courts.boundary"
        )

    caminho_raw = PASTA_CV / "data/raw/osm_tennis_sp_raw.json"
    if args.atualizar or not caminho_raw.exists() or caminho_raw.stat().st_size == 0:
        malha_wgs84 = gpd.read_file(caminho_malha).to_crs("EPSG:4326")
        bbox = tuple(float(v) for v in malha_wgs84.total_bounds)
        consulta = construir_consulta_overpass(bbox)
        logger.info("Consultando Overpass API para quadras de tenis em Sao Paulo...")
        consultar_overpass(consulta, destino_raw=caminho_raw)
    else:
        logger.info("Reutilizando cache local do OSM em: %s (use --atualizar para reconsultar).", caminho_raw)

    resumo = processar_resposta_overpass(caminho_raw=caminho_raw, caminho_malha=caminho_malha)
    logger.info(
        "Linha de base OSM concluida: total_sp=%d, cobertura=%s",
        resumo["total_dentro_sp"],
        resumo["por_status_cobertura"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
