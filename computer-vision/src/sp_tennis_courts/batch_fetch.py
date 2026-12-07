"""Download em lotes de janelas GeoSampa com retomada e registro de cobertura."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import geopandas as gpd
import pandas as pd

from sp_tennis_courts.config import PASTA_CV
from sp_tennis_courts.imagery import baixar_recorte_wms, validar_imagem_bytes
from sp_tennis_courts.logging_utils import configurar_logger


def _anexar_metadados_splits(
    gdf: gpd.GeoDataFrame,
    caminho_splits: Path,
) -> gpd.GeoDataFrame:
    """Preserva colunas split e estrato para blocos pertencentes aos splits oficiais."""
    gdf_out = gdf.copy()
    mapa_split: dict[str, str] = {}
    mapa_estrato: dict[str, str] = {}
    if caminho_splits.exists():
        splits = gpd.read_file(caminho_splits)
        for _, row in splits.iterrows():
            tid = str(row["tile_id"])
            mapa_split[tid] = str(row.get("split", ""))
            mapa_estrato[tid] = str(row.get("estrato", ""))

    gdf_out["split"] = [
        mapa_split.get(str(tid), "expansao_com_osm" if tem_osm else "fora_amostra")
        for tid, tem_osm in zip(gdf_out["tile_id"], gdf_out.get("tem_osm", False))
    ]
    gdf_out["estrato"] = [
        mapa_estrato.get(str(tid), "com_osm" if tem_osm else "sem_osm")
        for tid, tem_osm in zip(gdf_out["tile_id"], gdf_out.get("tem_osm", False))
    ]
    return gdf_out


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
    elif escopo == "splits_e_com_osm":
        gdf_splits = gpd.read_file(caminho_splits)
        gdf_grade = gpd.read_file(caminho_grade)
        ids_splits = set(gdf_splits["tile_id"].astype(str))
        extras = gdf_grade[(gdf_grade["tem_osm"] == True) & (~gdf_grade["tile_id"].astype(str).isin(ids_splits))].copy()
        extras["split"] = "expansao_com_osm"
        extras["estrato"] = "com_osm"
        gdf = gpd.GeoDataFrame(
            pd.concat([gdf_splits, extras], ignore_index=True),
            geometry="geometry",
            crs=gdf_splits.crs or gdf_grade.crs,
        )
    elif escopo in {"com_osm", "todos"}:
        gdf = gpd.read_file(caminho_grade)
        if escopo == "com_osm":
            gdf = gdf[gdf["tem_osm"] == True].copy()
        gdf = _anexar_metadados_splits(gdf, caminho_splits=caminho_splits)
    else:
        raise ValueError(
            f"Escopo invalido: {escopo}. Use dev, auditoria, splits, splits_e_com_osm, com_osm ou todos."
        )

    gdf = gdf.sort_values("tile_id").reset_index(drop=True)
    if limite is not None and limite > 0:
        gdf = gdf.iloc[:limite].copy()
    return gdf


def _processar_um_bloco(
    linha: Any,
    diretorio_tiles: Path,
    resolucao_m_px: float,
    crs_srs: str,
    fn_baixar: Callable[..., tuple[float, int, bool, tuple[int, int]]],
) -> tuple[str, str, str]:
    """Verifica cache local ou baixa janela WMS de um unico bloco."""
    tile_id = str(linha["tile_id"])
    arquivo_tile = diretorio_tiles / f"{tile_id}.png"

    # Retomada: reaproveita tile existente se for imagem valida
    if arquivo_tile.exists() and arquivo_tile.stat().st_size > 0:
        valida_cache, _, _ = validar_imagem_bytes(arquivo_tile.read_bytes())
        if valida_cache:
            return "em_cache", str(arquivo_tile), ""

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
            srs=crs_srs,
        )
        return ("baixado" if valida else "vazio"), str(arquivo_tile), ""
    except Exception as exc:
        return "falha", "", str(exc)[:200]


def baixar_lote_blocos(
    gdf_blocos: gpd.GeoDataFrame,
    diretorio_tiles: Path = PASTA_CV / "data/raw/tiles",
    destino_coverage_gpkg: Path = PASTA_CV / "outputs/coverage.gpkg",
    destino_resumo: Path = PASTA_CV / "outputs/coverage_summary.json",
    resolucao_m_px: float = 0.25,
    area_referencia_sp_km2: float = 1521.1739,
    fn_baixar: Callable[..., tuple[float, int, bool, tuple[int, int]]] = baixar_recorte_wms,
    max_workers: int = 1,
) -> dict[str, Any]:
    """Baixa janelas WMS para os blocos informados, pulando arquivos ja validos."""
    diretorio_tiles.mkdir(parents=True, exist_ok=True)
    crs_srs = str(gdf_blocos.crs or "EPSG:31983")
    linhas = [linha for _, linha in gdf_blocos.iterrows()]

    if max_workers > 1 and len(linhas) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            resultados = list(
                pool.map(
                    lambda ln: _processar_um_bloco(ln, diretorio_tiles, resolucao_m_px, crs_srs, fn_baixar),
                    linhas,
                )
            )
    else:
        resultados = [
            _processar_um_bloco(ln, diretorio_tiles, resolucao_m_px, crs_srs, fn_baixar)
            for ln in linhas
        ]

    registros_status = [r[0] for r in resultados]
    registros_arquivo = [r[1] for r in resultados]
    registros_erro = [r[2] for r in resultados]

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
        choices=["dev", "auditoria", "splits", "splits_e_com_osm", "com_osm", "todos"],
        help="Subconjunto de blocos a baixar.",
    )
    parser.add_argument("--limite", type=int, default=None, help="Limite maximo de blocos (teste rapido).")
    parser.add_argument("--resolucao", type=float, default=0.25, help="Resolucao em metros por pixel.")
    parser.add_argument("--workers", type=int, default=4, help="Numero de threads concorrentes para download WMS.")
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.batch_fetch")
    gdf_blocos = selecionar_blocos_alvo(escopo=args.split, limite=args.limite)
    logger.info(
        "Iniciando download em lotes: escopo=%s, blocos=%d, workers=%d",
        args.split,
        len(gdf_blocos),
        args.workers,
    )

    resumo = baixar_lote_blocos(
        gdf_blocos=gdf_blocos,
        resolucao_m_px=args.resolucao,
        max_workers=args.workers,
    )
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
