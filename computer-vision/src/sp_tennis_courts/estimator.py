"""Estimador estratificado municipal (Horvitz-Thompson + FPC + bootstrap) com intervalo de confianca."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.logging_utils import configurar_logger

Z_95 = 1.959963984540054


def calcular_estimativa_estratificada(
    contagens_por_estrato: dict[str, list[int]],
    tamanhos_universo: dict[str, int],
    n_bootstrap: int = 5000,
    semente: int = 42,
    total_confirmado_observado: int = 0,
) -> dict[str, Any]:
    """Calcula total estimado estratificado, erro padrao com FPC e ICs 95% (analitico e bootstrap)."""
    estratos_ordenados = sorted(tamanhos_universo.keys())
    if not estratos_ordenados:
        raise ValueError("tamanhos_universo nao pode ser vazio.")

    total_estimado = 0.0
    variancia_total = 0.0
    detalhes_estratos: dict[str, Any] = {}
    arrays_amostras: dict[str, np.ndarray] = {}

    for estrato in estratos_ordenados:
        n_pop = int(tamanhos_universo[estrato])
        valores = np.asarray(contagens_por_estrato.get(estrato, []), dtype=np.float64)
        n_amostra = int(valores.size)
        if n_amostra < 2:
            raise ValueError(f"Estrato '{estrato}' precisa de ao menos 2 blocos para estimar variancia (n={n_amostra}).")
        if n_pop < n_amostra:
            raise ValueError(f"Universo ({n_pop}) menor que a amostra ({n_amostra}) no estrato '{estrato}'.")

        media = float(valores.mean())
        var_amostral = float(valores.var(ddof=1))
        fpc = 1.0 - (float(n_amostra) / float(n_pop)) if n_pop > 0 else 1.0
        var_total_estrato = (float(n_pop) ** 2) * fpc * (var_amostral / float(n_amostra))
        total_estrato = float(n_pop) * media

        total_estimado += total_estrato
        variancia_total += var_total_estrato
        arrays_amostras[estrato] = valores

        detalhes_estratos[estrato] = {
            "blocos_universo": n_pop,
            "blocos_auditados": n_amostra,
            "fracao_amostral": round(n_amostra / n_pop, 6) if n_pop > 0 else 0.0,
            "total_observado_amostra": int(valores.sum()),
            "media_por_bloco": round(media, 4),
            "desvio_padrao_amostral": round(math.sqrt(var_amostral), 4),
            "total_estimado_estrato": round(total_estrato, 2),
            "erro_padrao_estrato": round(math.sqrt(var_total_estrato), 2),
        }

    erro_padrao = math.sqrt(variancia_total)
    ic95_analitico_inf_bruto = total_estimado - Z_95 * erro_padrao
    ic95_analitico_sup = total_estimado + Z_95 * erro_padrao
    ic95_analitico_inf = max(float(total_confirmado_observado), ic95_analitico_inf_bruto)

    # Bootstrap estratificado respeitando FPC aproximada (reamostragem dentro de cada estrato)
    rng = np.random.default_rng(semente)
    totais_boot = np.zeros(n_bootstrap, dtype=np.float64)
    for estrato in estratos_ordenados:
        n_pop = int(tamanhos_universo[estrato])
        vals = arrays_amostras[estrato]
        n_amostra = vals.size
        fator_escala = math.sqrt(1.0 - (float(n_amostra) / float(n_pop))) if n_pop > 0 else 1.0
        media_orig = float(vals.mean())
        idx = rng.integers(0, n_amostra, size=(n_bootstrap, n_amostra))
        medias_boot = vals[idx].mean(axis=1)
        # Centraliza desvios com fator sqrt(1 - f) para refletir correcao de populacao finita
        totais_estrato_boot = float(n_pop) * (media_orig + fator_escala * (medias_boot - media_orig))
        totais_boot += totais_estrato_boot

    boot_inf = max(float(total_confirmado_observado), float(np.percentile(totais_boot, 2.5)))
    boot_sup = float(np.percentile(totais_boot, 97.5))

    return {
        "total_estimado_municipal": round(total_estimado, 2),
        "erro_padrao": round(erro_padrao, 2),
        "ic95_analitico": [round(ic95_analitico_inf, 2), round(ic95_analitico_sup, 2)],
        "ic95_analitico_bruto": [round(ic95_analitico_inf_bruto, 2), round(ic95_analitico_sup, 2)],
        "ic95_bootstrap": [round(boot_inf, 2), round(boot_sup, 2)],
        "n_bootstrap": int(n_bootstrap),
        "semente_bootstrap": int(semente),
        "por_estrato": detalhes_estratos,
    }


def gerar_estimativa_municipal(
    caminho_grade: Path = PASTA_CV / "data/interim/sp_grid.gpkg",
    caminho_splits: Path = PASTA_CV / "data/processed/splits.gpkg",
    caminho_referencia: Path = PASTA_CV / "data/processed/referencia_auditoria.gpkg",
    caminho_courts: Path = PASTA_CV / "outputs/courts.geojson",
    destino_json: Path = PASTA_CV / "outputs/municipal_estimate.json",
    caminho_config: Path = CAMINHO_CONFIG_PADRAO,
    n_bootstrap: int = 5000,
    semente: int = 42,
) -> dict[str, Any]:
    """Calcula estimativa municipal estratificada (quando ha referencia anotada) e consolida inventario."""
    definicoes = carregar_definicoes(caminho_config)
    crs_trabalho = definicoes["projeto"]["crs_trabalho"]

    grade = gpd.read_file(caminho_grade).to_crs(crs_trabalho)
    splits = gpd.read_file(caminho_splits).to_crs(crs_trabalho)

    tamanhos_universo = {
        "com_osm": int((grade["tem_osm"] == True).sum()),
        "sem_osm": int((grade["tem_osm"] == False).sum()),
    }

    blocos_aud = splits[splits["split"] == "auditoria"].copy()
    if "estrato" not in blocos_aud.columns:
        blocos_aud["estrato"] = np.where(blocos_aud["tem_osm"], "com_osm", "sem_osm")

    amostra_reservada = {
        str(k): int(v) for k, v in blocos_aud["estrato"].value_counts().to_dict().items()
    }

    contagem_inventario: dict[str, int] = {}
    total_confirmado_obs = 0
    if caminho_courts.exists():
        courts = gpd.read_file(caminho_courts).to_crs(crs_trabalho)
        if not courts.empty and "classe_final" in courts.columns:
            contagem_inventario = {
                str(k): int(v) for k, v in courts["classe_final"].value_counts().to_dict().items()
            }
            total_confirmado_obs = int(contagem_inventario.get("confirmada", 0))

    premissas = [
        "Estimador estratificado (Horvitz-Thompson) sobre os estratos disjuntos com_osm e sem_osm da grade 500m.",
        "Variancia calculada com Correcao de Populacao Finita (FPC = 1 - n_h / N_h) por estrato.",
        "A amostra de auditoria evita vizinhanca imediata com blocos dev para impedir vazamento espacial.",
        "Contagem observada confirmada nao substitui nem se confunde com a projecao estatistica municipal.",
    ]

    if not caminho_referencia.exists():
        relatorio: dict[str, Any] = {
            "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "aguardando_referencia_anotada",
            "observacao": (
                "Arquivo referencia_auditoria.gpkg nao encontrado; registradas definicoes dos estratos, "
                "amostra reservada e contagem observada no inventario sem extrapolar total municipal."
            ),
            "universo_estratos": {
                **tamanhos_universo,
                "total_blocos": sum(tamanhos_universo.values()),
            },
            "amostra_auditoria_reservada": amostra_reservada,
            "inventario_observado_classes": contagem_inventario,
            "premissas_e_limitacoes": premissas,
        }
    else:
        ref = gpd.read_file(caminho_referencia).to_crs(crs_trabalho)
        centroides_ref = ref.copy()
        if not centroides_ref.empty:
            centroides_ref["geometry"] = centroides_ref.geometry.centroid

        contagens_por_estrato: dict[str, list[int]] = {"com_osm": [], "sem_osm": []}
        for _, bloco in blocos_aud.iterrows():
            estrato = str(bloco["estrato"])
            if estrato not in contagens_por_estrato:
                contagens_por_estrato[estrato] = []
            if centroides_ref.empty:
                n_quadras = 0
            else:
                n_quadras = int(centroides_ref.geometry.within(bloco["geometry"]).sum())
            contagens_por_estrato[estrato].append(n_quadras)

        estimativa = calcular_estimativa_estratificada(
            contagens_por_estrato=contagens_por_estrato,
            tamanhos_universo=tamanhos_universo,
            n_bootstrap=n_bootstrap,
            semente=semente,
            total_confirmado_observado=total_confirmado_obs,
        )
        relatorio = {
            "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "estimativa_auditada",
            "universo_estratos": {
                **tamanhos_universo,
                "total_blocos": sum(tamanhos_universo.values()),
            },
            "amostra_auditoria_reservada": amostra_reservada,
            "inventario_observado_classes": contagem_inventario,
            "estimativa_estratificada": estimativa,
            "premissas_e_limitacoes": premissas,
        }

    destino_json.parent.mkdir(parents=True, exist_ok=True)
    destino_json.write_text(json.dumps(relatorio, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return relatorio


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para o estimador estratificado municipal."""
    parser = argparse.ArgumentParser(description="Calcula estimativa municipal estratificada de quadras.")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Numero de reamostragens bootstrap.")
    parser.add_argument("--semente", type=int, default=42, help="Semente deterministica do bootstrap.")
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.estimator")
    logger.info("Executando estimador estratificado municipal...")
    relatorio = gerar_estimativa_municipal(n_bootstrap=args.bootstrap, semente=args.semente)
    if relatorio["status"] == "estimativa_auditada":
        est = relatorio["estimativa_estratificada"]
        logger.info(
            "Estimativa auditada: total=%.1f +- %.1f (IC95%% analitico=%s, IC95%% bootstrap=%s)",
            est["total_estimado_municipal"],
            est["erro_padrao"],
            est["ic95_analitico"],
            est["ic95_bootstrap"],
        )
    else:
        logger.info("Estimador concluido: status=%s", relatorio["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
