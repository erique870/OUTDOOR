"""Ponto de entrada (CLI) do pipeline de contagem de quadras de tenis em Sao Paulo."""

import argparse
from pathlib import Path
from typing import Any

import geopandas as gpd

from sp_tennis_courts.audit import executar_auditoria
from sp_tennis_courts.batch_fetch import baixar_lote_blocos, selecionar_blocos_alvo
from sp_tennis_courts.boundary import baixar_malha_ibge, processar_malha_municipal
from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.detector import rodar_detector_em_lote
from sp_tennis_courts.grid import gerar_grade_municipal
from sp_tennis_courts.logging_utils import configurar_logger
from sp_tennis_courts.neural_detector import CAMINHO_CHECKPOINT_V5, rodar_detector_v5_em_lote
from sp_tennis_courts.osm_baseline import (
    construir_consulta_overpass,
    consultar_overpass,
    processar_resposta_overpass,
)
from sp_tennis_courts.reconcile import executar_reconciliacao
from sp_tennis_courts.splits import gerar_splits_geograficos
from sp_tennis_courts.verifier import verificar_candidatos

DIRETORIOS_ESPERADOS = (
    PASTA_CV / "configs",
    PASTA_CV / "data/raw",
    PASTA_CV / "data/interim",
    PASTA_CV / "data/processed",
    PASTA_CV / "outputs",
    PASTA_CV / "logs",
    PASTA_CV / "report",
    PASTA_CV / "checkpoints",
)


def executar_dry_run(
    caminho_config: Path | str = CAMINHO_CONFIG_PADRAO,
    diretorio_logs: Path | str = PASTA_CV / "logs",
) -> Path:
    """Valida configuracoes, estrutura de pastas e registra log inicial."""
    logger, caminho_log = configurar_logger(diretorio_logs=diretorio_logs)
    logger.info("Iniciando verificacao do pipeline (modo dry-run).")

    definicoes = carregar_definicoes(caminho_config)
    logger.info(
        "Definicoes carregadas: municipio=%s (%s), crs_trabalho=%s, grade_nucleo=%sm",
        definicoes["territorio"]["municipio"],
        definicoes["territorio"]["codigo_ibge"],
        definicoes["projeto"]["crs_trabalho"],
        definicoes["grade"]["nucleo_m"],
    )

    ausentes = [str(p) for p in DIRETORIOS_ESPERADOS if not p.exists()]
    if ausentes:
        raise FileNotFoundError(f"Diretorios obrigatorios ausentes: {', '.join(ausentes)}")

    logger.info("Estrutura de diretorios validada com sucesso.")
    logger.info("Log registrado em: %s", caminho_log)
    return caminho_log


def executar_demo(
    caminho_config: Path | str = CAMINHO_CONFIG_PADRAO,
    limite_blocos: int = 3,
    diretorio_demo: Path = PASTA_CV / "outputs/demo",
    diretorio_evidencias_demo: Path = PASTA_CV / "report/evidencias_demo",
    usar_clip: bool = True,
    fn_pontuar_clip: Any = None,
    usar_v5: bool = True,
    fn_pontuar_v5: Any = None,
) -> Path:
    """Executa o fluxo ponta a ponta em diretorio isolado, inclusive em clone limpo."""
    logger, caminho_log = configurar_logger(nome="sp_tennis_courts.demo")
    logger.info("Iniciando demonstracao ponta a ponta isolada (limite=%d blocos)...", limite_blocos)

    carregar_definicoes(caminho_config)
    diretorio_demo.mkdir(parents=True, exist_ok=True)
    caminho_malha = PASTA_CV / "data/raw/sp_municipio_31983.gpkg"
    if not caminho_malha.exists():
        logger.info("Malha municipal ausente; baixando do IBGE...")
        raw_malha = baixar_malha_ibge()
        processar_malha_municipal(
            caminho_raw=raw_malha,
            destino_gpkg=caminho_malha,
            caminho_config=Path(caminho_config),
            caminho_manifesto=diretorio_demo / "manifest_demo.json",
        )

    caminho_osm = PASTA_CV / "data/interim/osm_tennis_sp.geojson"
    if not caminho_osm.exists():
        logger.info("Base OSM ausente; consultando Overpass API...")
        malha_wgs84 = gpd.read_file(caminho_malha).to_crs("EPSG:4326")
        bbox = tuple(float(v) for v in malha_wgs84.total_bounds)
        raw_osm = consultar_overpass(construir_consulta_overpass(bbox))
        processar_resposta_overpass(
            caminho_raw=raw_osm,
            caminho_malha=caminho_malha,
            destino_geojson=caminho_osm,
            destino_resumo=diretorio_demo / "osm_baseline_summary.json",
            caminho_config=Path(caminho_config),
            caminho_manifesto=diretorio_demo / "manifest_demo.json",
        )

    caminho_grade = PASTA_CV / "data/interim/sp_grid.gpkg"
    if not caminho_grade.exists():
        gerar_grade_municipal(
            caminho_malha=caminho_malha,
            caminho_osm=caminho_osm,
            destino_gpkg=caminho_grade,
            destino_resumo=diretorio_demo / "grid_summary.json",
            caminho_config=Path(caminho_config),
        )

    caminho_splits = PASTA_CV / "data/processed/splits.gpkg"
    if not caminho_splits.exists():
        gerar_splits_geograficos(
            caminho_grade=caminho_grade,
            destino_gpkg=caminho_splits,
            destino_resumo=diretorio_demo / "splits_summary.json",
        )
    caminho_cov_demo = diretorio_demo / "coverage.gpkg"
    caminho_det_demo = PASTA_CV / "data/interim/deteccoes_demo.gpkg"
    caminho_courts_demo = diretorio_demo / "courts.geojson"
    caminho_reviews_demo = diretorio_demo / "reviews.csv"

    blocos = selecionar_blocos_alvo(
        escopo="dev",
        caminho_splits=caminho_splits,
        caminho_grade=caminho_grade,
        limite=limite_blocos,
    )
    res_cov = baixar_lote_blocos(
        gdf_blocos=blocos,
        destino_coverage_gpkg=caminho_cov_demo,
        destino_resumo=diretorio_demo / "coverage_summary.json",
    )
    res_det: dict[str, Any] | None = None
    if usar_v5 and (fn_pontuar_v5 is not None or (usar_clip and CAMINHO_CHECKPOINT_V5.is_file())):
        try:
            res_det = rodar_detector_v5_em_lote(
                caminho_coverage=caminho_cov_demo,
                destino_gpkg=caminho_det_demo,
                destino_resumo=diretorio_demo / "detector_summary.json",
                caminho_checkpoint=CAMINHO_CHECKPOINT_V5,
                fn_pontuar_janelas=fn_pontuar_v5,
            )
            logger.info("Detector neural v5 na demo: deteccoes_brutas=%d", res_det["total_deteccoes_brutas"])
        except Exception as exc:
            logger.warning("Detector neural v5 indisponivel neste ambiente (%s); usando baseline v3.", exc)
            res_det = None

    if res_det is None:
        res_det = rodar_detector_em_lote(
            caminho_coverage=caminho_cov_demo,
            destino_gpkg=caminho_det_demo,
            destino_resumo=diretorio_demo / "detector_summary.json",
        )
    res_inv = executar_reconciliacao(
        caminho_deteccoes=caminho_det_demo,
        caminho_osm=caminho_osm,
        caminho_coverage=caminho_cov_demo,
        destino_courts_geojson=caminho_courts_demo,
        destino_reviews=caminho_reviews_demo,
        destino_resumo=diretorio_demo / "inventory_summary.json",
        caminho_config=Path(caminho_config),
        escopo="cobertura",
    )
    if usar_clip:
        try:
            res_clip = verificar_candidatos(
                caminho_courts=caminho_courts_demo,
                caminho_coverage=caminho_cov_demo,
                destino_gpkg=PASTA_CV / "data/interim/inventario_verificado_demo_clip.gpkg",
                destino_resumo=diretorio_demo / "verifier_summary.json",
                caminho_config=Path(caminho_config),
                caminho_manifesto=diretorio_demo / "manifest_demo.json",
                fn_pontuar=fn_pontuar_clip,
                atualizar_courts=True,
                caminho_reviews=caminho_reviews_demo,
                caminho_inventory_summary=diretorio_demo / "inventory_summary.json",
            )
            logger.info(
                "Verificador CLIP na demo: avaliados=%d, veredictos=%s",
                res_clip["total_avaliados"],
                res_clip["por_veredicto_clip"],
            )
        except Exception as exc:
            logger.warning(
                "Verificador CLIP indisponivel neste ambiente (%s); prosseguindo na demo sem CLIP.",
                exc,
            )

    res_aud = executar_auditoria(
        caminho_coverage=caminho_cov_demo,
        caminho_courts=caminho_courts_demo,
        caminho_deteccoes=caminho_det_demo,
        caminho_osm=caminho_osm,
        destino_metrics=diretorio_demo / "metrics.json",
        diretorio_evidencias=diretorio_evidencias_demo,
        caminho_config=Path(caminho_config),
    )

    logger.info(
        "Demo concluida em %s: blocos_validos=%d, deteccoes_brutas=%d, inventario=%d, evidencias=%d",
        diretorio_demo,
        res_cov["blocos_validos"],
        res_det["total_deteccoes_brutas"],
        res_inv["total_inventario"],
        len(res_aud["evidencias_geradas"]),
    )
    logger.info("Log completo registrado em: %s", caminho_log)
    return caminho_log


def construir_parser() -> argparse.ArgumentParser:
    """Constroi o parser de argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        prog="sp_tennis_courts",
        description="Pipeline reproduzivel para contagem de quadras de tenis descobertas em Sao Paulo.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=CAMINHO_CONFIG_PADRAO,
        help="Caminho para o arquivo YAML de definicoes operacionais.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida configuracoes, diretorios e logging sem baixar dados ou rodar inferencia.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Executa o fluxo ponta a ponta no recorte de demonstracao (usa cache local).",
    )
    parser.add_argument(
        "--sem-clip",
        action="store_true",
        help="Executa a demo sem a etapa de verificacao zero-shot CLIP.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Funcao principal da CLI."""
    parser = construir_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        executar_dry_run(caminho_config=args.config)
        return 0

    if args.demo:
        executar_demo(caminho_config=args.config, usar_clip=not args.sem_clip)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
