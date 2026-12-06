"""Amostragem estratificada e espacialmente separada para desenvolvimento e auditoria."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np

from sp_tennis_courts.config import PASTA_CV
from sp_tennis_courts.logging_utils import configurar_logger


def _eh_vizinho_ou_igual(col_a: int, row_a: int, col_b: int, row_b: int) -> bool:
    """Retorna True se dois blocos forem iguais ou vizinhos (incluindo diagonais)."""
    return abs(col_a - col_b) <= 1 and abs(row_a - row_b) <= 1


def verificar_vazamento_espacial(gdf_splits: gpd.GeoDataFrame) -> int:
    """Conta pares (dev, auditoria) que sao vizinhos diretos ou coincidentes."""
    dev = gdf_splits[gdf_splits["split"] == "dev"]
    aud = gdf_splits[gdf_splits["split"] == "auditoria"]
    conflitos = 0
    for _, linha_d in dev.iterrows():
        for _, linha_a in aud.iterrows():
            if _eh_vizinho_ou_igual(
                int(linha_d["col"]),
                int(linha_d["row"]),
                int(linha_a["col"]),
                int(linha_a["row"]),
            ):
                conflitos += 1
    return conflitos


def gerar_splits_geograficos(
    caminho_grade: Path = PASTA_CV / "data/interim/sp_grid.gpkg",
    destino_gpkg: Path = PASTA_CV / "data/processed/splits.gpkg",
    destino_resumo: Path = PASTA_CV / "outputs/splits_summary.json",
    n_dev_com_osm: int = 15,
    n_dev_sem_osm: int = 15,
    n_aud_com_osm: int = 15,
    n_aud_sem_osm: int = 15,
    semente: int = 42,
) -> dict[str, Any]:
    """Seleciona blocos estratificados para dev e auditoria sem vizinhanca entre si."""
    grade = gpd.read_file(caminho_grade)
    rng = np.random.default_rng(semente)

    selecionados_dev: list[int] = []
    selecionados_aud: list[int] = []
    coords_dev: list[tuple[int, int]] = []
    coords_aud: list[tuple[int, int]] = []

    def _selecionar_estrato(
        mascara_estrato: Any,
        alvo_dev: int,
        alvo_aud: int,
        nome_estrato: str,
    ) -> None:
        indices = grade.index[mascara_estrato].to_numpy().copy()
        rng.shuffle(indices)

        cont_dev = 0
        cont_aud = 0

        for idx in indices:
            col = int(grade.at[idx, "col"])
            row = int(grade.at[idx, "row"])

            if cont_aud < alvo_aud and not any(
                _eh_vizinho_ou_igual(col, row, dc, dr) for dc, dr in coords_dev
            ):
                selecionados_aud.append(int(idx))
                coords_aud.append((col, row))
                cont_aud += 1
            elif cont_dev < alvo_dev and not any(
                _eh_vizinho_ou_igual(col, row, ac, ar) for ac, ar in coords_aud
            ):
                selecionados_dev.append(int(idx))
                coords_dev.append((col, row))
                cont_dev += 1

            if cont_dev >= alvo_dev and cont_aud >= alvo_aud:
                break

        if cont_dev < alvo_dev or cont_aud < alvo_aud:
            raise ValueError(
                f"Blocos insuficientes no estrato '{nome_estrato}' respeitando separacao espacial: "
                f"dev={cont_dev}/{alvo_dev}, auditoria={cont_aud}/{alvo_aud}."
            )

    _selecionar_estrato(grade["tem_osm"] == True, n_dev_com_osm, n_aud_com_osm, "com_osm")
    _selecionar_estrato(grade["tem_osm"] == False, n_dev_sem_osm, n_aud_sem_osm, "sem_osm")

    gdf_dev = grade.loc[selecionados_dev].copy()
    gdf_dev["split"] = "dev"
    gdf_aud = grade.loc[selecionados_aud].copy()
    gdf_aud["split"] = "auditoria"

    gdf_splits = gpd.GeoDataFrame(
        gpd.pd.concat([gdf_dev, gdf_aud], ignore_index=True),
        geometry="geometry",
        crs=grade.crs,
    )
    gdf_splits["estrato"] = np.where(gdf_splits["tem_osm"], "com_osm", "sem_osm")

    conflitos = verificar_vazamento_espacial(gdf_splits)
    if conflitos != 0:
        raise RuntimeError(f"Vazamento espacial detectado entre dev e auditoria: {conflitos} pares.")

    destino_gpkg.parent.mkdir(parents=True, exist_ok=True)
    gdf_splits.to_file(destino_gpkg, driver="GPKG")

    resumo = {
        "data_geracao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "semente": semente,
        "universo_blocos": {
            "total": int(len(grade)),
            "com_osm": int((grade["tem_osm"] == True).sum()),
            "sem_osm": int((grade["tem_osm"] == False).sum()),
        },
        "amostra": {
            "dev_com_osm": int(((gdf_splits["split"] == "dev") & (gdf_splits["estrato"] == "com_osm")).sum()),
            "dev_sem_osm": int(((gdf_splits["split"] == "dev") & (gdf_splits["estrato"] == "sem_osm")).sum()),
            "auditoria_com_osm": int(((gdf_splits["split"] == "auditoria") & (gdf_splits["estrato"] == "com_osm")).sum()),
            "auditoria_sem_osm": int(((gdf_splits["split"] == "auditoria") & (gdf_splits["estrato"] == "sem_osm")).sum()),
        },
        "vazamento_espacial_vizinhos": conflitos,
        "arquivo_splits": str(destino_gpkg),
    }

    destino_resumo.parent.mkdir(parents=True, exist_ok=True)
    destino_resumo.write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return resumo


def main() -> int:
    """Ponto de entrada CLI para geracao dos splits geograficos."""
    logger, _ = configurar_logger(nome="sp_tennis_courts.splits")
    logger.info("Gerando splits geograficos estratificados (dev vs auditoria)...")
    resumo = gerar_splits_geograficos()
    logger.info(
        "Splits concluidos: amostra=%s, vazamento_espacial=%d",
        resumo["amostra"],
        resumo["vazamento_espacial_vizinhos"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
