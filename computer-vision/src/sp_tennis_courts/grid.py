"""Geracao da grade municipal de processamento com nucleo unico e margem de sobreposicao."""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely.geometry import box

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.logging_utils import configurar_logger


def gerar_grade_municipal(
    caminho_malha: Path = PASTA_CV / "data/raw/sp_municipio_31983.gpkg",
    caminho_osm: Path | None = PASTA_CV / "data/interim/osm_tennis_sp.geojson",
    destino_gpkg: Path = PASTA_CV / "data/interim/sp_grid.gpkg",
    destino_resumo: Path = PASTA_CV / "outputs/grid_summary.json",
    caminho_config: Path = CAMINHO_CONFIG_PADRAO,
) -> dict[str, Any]:
    """Gera grade metrica deterministica com nucleo disjunto e janela com sobreposicao."""
    definicoes = carregar_definicoes(caminho_config)
    crs_trabalho = definicoes["projeto"]["crs_trabalho"]
    nucleo_m = float(definicoes["grade"]["nucleo_m"])
    sobreposicao_m = float(definicoes["grade"]["sobreposicao_m"])

    malha = gpd.read_file(caminho_malha).to_crs(crs_trabalho)
    poligono_sp = malha.geometry.union_all()
    minx, miny, maxx, maxy = poligono_sp.bounds

    # Alinha a origem da grade a multiplos exatos de nucleo_m para determinismo
    origem_x = math.floor(minx / nucleo_m) * nucleo_m
    origem_y = math.floor(miny / nucleo_m) * nucleo_m
    n_cols = math.ceil((maxx - origem_x) / nucleo_m)
    n_rows = math.ceil((maxy - origem_y) / nucleo_m)

    candidatos: list[dict[str, Any]] = []
    for col in range(n_cols):
        x0 = origem_x + col * nucleo_m
        x1 = x0 + nucleo_m
        for row in range(n_rows):
            y0 = origem_y + row * nucleo_m
            y1 = y0 + nucleo_m
            nucleo = box(x0, y0, x1, y1)
            if not nucleo.intersects(poligono_sp):
                continue

            area_sp = float(nucleo.intersection(poligono_sp).area)
            if area_sp <= 0.0:
                continue

            candidatos.append(
                {
                    "tile_id": f"SP_{col:03d}_{row:03d}",
                    "col": col,
                    "row": row,
                    "nucleo_minx": x0,
                    "nucleo_miny": y0,
                    "nucleo_maxx": x1,
                    "nucleo_maxy": y1,
                    "janela_minx": x0 - sobreposicao_m,
                    "janela_miny": y0 - sobreposicao_m,
                    "janela_maxx": x1 + sobreposicao_m,
                    "janela_maxy": y1 + sobreposicao_m,
                    "area_dentro_sp_m2": round(area_sp, 2),
                    "geometry": nucleo,
                }
            )

    gdf_grade = gpd.GeoDataFrame(candidatos, geometry="geometry", crs=crs_trabalho)

    # Marca presenca de candidatos OSM no nucleo de cada bloco
    gdf_grade["qtd_osm"] = 0
    if caminho_osm is not None and Path(caminho_osm).exists():
        gdf_osm = gpd.read_file(caminho_osm).to_crs(crs_trabalho)
        if not gdf_osm.empty:
            centroides_osm = gdf_osm.copy()
            centroides_osm["geometry"] = centroides_osm.geometry.centroid
            juncao = gpd.sjoin(
                centroides_osm[["osm_id", "geometry"]],
                gdf_grade[["tile_id", "geometry"]],
                how="inner",
                predicate="within",
            )
            contagem_por_bloco = juncao.groupby("tile_id")["osm_id"].count().to_dict()
            gdf_grade["qtd_osm"] = gdf_grade["tile_id"].map(contagem_por_bloco).fillna(0).astype(int)

    gdf_grade["tem_osm"] = gdf_grade["qtd_osm"] > 0

    destino_gpkg.parent.mkdir(parents=True, exist_ok=True)
    gdf_grade.to_file(destino_gpkg, driver="GPKG")

    resumo = {
        "data_geracao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "crs_trabalho": crs_trabalho,
        "nucleo_m": nucleo_m,
        "sobreposicao_m": sobreposicao_m,
        "janela_lado_m": nucleo_m + 2.0 * sobreposicao_m,
        "total_blocos": int(len(gdf_grade)),
        "blocos_com_osm": int(gdf_grade["tem_osm"].sum()),
        "blocos_sem_osm": int((~gdf_grade["tem_osm"]).sum()),
        "area_coberta_nucleos_km2": round(float(gdf_grade["area_dentro_sp_m2"].sum() / 1_000_000.0), 4),
        "arquivo_grade": str(destino_gpkg),
    }

    destino_resumo.parent.mkdir(parents=True, exist_ok=True)
    destino_resumo.write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return resumo


def main() -> int:
    """Ponto de entrada CLI para geracao da grade municipal de Sao Paulo."""
    logger, _ = configurar_logger(nome="sp_tennis_courts.grid")
    logger.info("Gerando grade municipal de processamento...")
    resumo = gerar_grade_municipal()
    logger.info(
        "Grade concluida: total_blocos=%d, com_osm=%d, sem_osm=%d, area_nucleos=%.2f km2",
        resumo["total_blocos"],
        resumo["blocos_com_osm"],
        resumo["blocos_sem_osm"],
        resumo["area_coberta_nucleos_km2"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
