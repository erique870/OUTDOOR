"""Download em lotes de janelas GeoSampa com retomada e registro de cobertura."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import geopandas as gpd

from sp_tennis_courts.config import PASTA_CV
from sp_tennis_courts.imagery import baixar_recorte_wms, validar_imagem_bytes
from sp_tennis_courts.logging_utils import configurar_logger


def selecionar_blocos_alvo(
    escopo: str,
    caminho_splits: Path = PASTA_CV / "data/processed/splits.gpkg",
    caminho_grade: Path = PASTA_CV / "data/interim/sp_grid.gpkg",
    limite: int | None = None,
) -> gpd.GeoDataFrame:
    """Seleciona o subconjunto de blocos conforme o escopo pedido."""
    if escopo in {"dev", "auditoria", "splits"}:
        gdf = gpd.read_file(caminho_splits)
        if escopo in {"dev", "auditoria"}:
            gdf = gdf[gdf["split"] == escopo].copy()
    elif escopo in {"com_osm", "todos"}:
        gdf = gpd.read_file(caminho_grade)
        if escopo == "com_osm":
            gdf = gdf[gdf["tem_osm"] == True].copy()
    else:
        raise ValueError(f"Escopo invalido: {escopo}. Use dev, auditoria, splits, com_osm ou todos.")

    gdf = gdf.sort_values("tile_id").reset_index(drop=True)
    if limite is not None and limite > 0:
        gdf = gdf.iloc[:limite].copy()
    return gdf


def baixar_lote_blocos(
    gdf_blocos: gpd.GeoDataFrame,
    diretorio_tiles: Path = PASTA_CV / "data/raw/tiles",
    destino_coverage_gpkg: Path = PASTA_CV / "outputs/coverage.gpkg",
    destino_resumo: Path = PASTA_CV / "outputs/coverage_summary.json",
    resolucao_m_px: float = 0.25,
    area_referencia_sp_km2: float = 1521.1739,
    fn_baixar: Callable[..., tuple[float, int, bool, tuple[int, int]]] = baixar_recorte_wms,
) -> dict[str, Any]:
    """Baixa janelas WMS para os blocos informados, pulando arquivos ja validos."""
    diretorio_tiles.mkdir(parents=True, exist_ok=True)
    registros_status: list[str] = []
    registros_arquivo: list[str] = []
    registros_erro: list[str] = []

    for _, linha in gdf_blocos.iterrows():
        tile_id = str(linha["tile_id"])
        arquivo_tile = diretorio_tiles / f"{tile_id}.png"

        # Retomada: reaproveita tile existente se for imagem valida
        if arquivo_tile.exists() and arquivo_tile.stat().st_size > 0:
            valida_cache, _, _ = validar_imagem_bytes(arquivo_tile.read_bytes())
            if valida_cache:
                registros_status.append("em_cache")
                registros_arquivo.append(str(arquivo_tile))
                registros_erro.append("")
                continue

        bbox = (
            float(linha["janela_minx"]),
            float(linha["janela_miny"]),
            float(linha["janela_maxx"]),
            float(linha["janela_maxy"]),
        )
        largura_px = max(1, int(round((bbox[2] - bbox[0]) / resolucao_m_px)))
        altura_px = max(1, int(round((bbox[3] - bbox[1]) / resolucao_m_px)))

        try:
            _, _, valida, _ = fn_baixar(
                bbox=bbox,
                largura_px=largura_px,
                altura_px=altura_px,
                destino=arquivo_tile,
                srs=str(gdf_blocos.crs or "EPSG:31983"),
            )
            registros_status.append("baixado" if valida else "vazio")
            registros_arquivo.append(str(arquivo_tile))
            registros_erro.append("")
        except Exception as exc:
            registros_status.append("falha")
            registros_arquivo.append("")
            registros_erro.append(str(exc)[:200])

    gdf_cov = gdf_blocos.copy()
    gdf_cov["status_cobertura"] = registros_status
    gdf_cov["arquivo_tile"] = registros_arquivo
    gdf_cov["erro_cobertura"] = registros_erro

    destino_coverage_gpkg.parent.mkdir(parents=True, exist_ok=True)
    gdf_cov.to_file(destino_coverage_gpkg, driver="GPKG")

    contagem = gdf_cov["status_cobertura"].value_counts().to_dict()
    validos = gdf_cov["status_cobertura"].isin(["baixado", "em_cache"])
    area_processada_km2 = float(gdf_cov.loc[validos, "area_dentro_sp_m2"].sum() / 1_000_000.0)
    fracao_sp = area_processada_km2 / area_referencia_sp_km2 if area_referencia_sp_km2 > 0 else 0.0

    resumo = {
        "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "resolucao_m_px": resolucao_m_px,
        "total_blocos_alvo": int(len(gdf_cov)),
        "por_status": {str(k): int(v) for k, v in contagem.items()},
        "blocos_validos": int(validos.sum()),
        "area_processada_km2": round(area_processada_km2, 4),
        "fracao_municipio_sp": round(fracao_sp, 6),
        "arquivo_coverage": str(destino_coverage_gpkg),
    }

    destino_resumo.parent.mkdir(parents=True, exist_ok=True)
    destino_resumo.write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return resumo


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para download em lotes com retomada."""
    parser = argparse.ArgumentParser(description="Download em lotes de janelas do GeoSampa.")
    parser.add_argument(
        "--split",
        default="dev",
        choices=["dev", "auditoria", "splits", "com_osm", "todos"],
        help="Subconjunto de blocos a baixar.",
    )
    parser.add_argument("--limite", type=int, default=None, help="Limite maximo de blocos (teste rapido).")
    parser.add_argument("--resolucao", type=float, default=0.25, help="Resolucao em metros por pixel.")
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.batch_fetch")
    gdf_blocos = selecionar_blocos_alvo(escopo=args.split, limite=args.limite)
    logger.info("Iniciando download em lotes: escopo=%s, blocos=%d", args.split, len(gdf_blocos))

    resumo = baixar_lote_blocos(gdf_blocos=gdf_blocos, resolucao_m_px=args.resolucao)
    logger.info(
        "Lote concluido: validos=%d/%d, por_status=%s, area=%.4f km2",
        resumo["blocos_validos"],
        resumo["total_blocos_alvo"],
        resumo["por_status"],
        resumo["area_processada_km2"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
