"""Ponto de entrada (CLI) do pipeline de contagem de quadras de tenis em Sao Paulo."""

import argparse
from pathlib import Path

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.logging_utils import configurar_logger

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
    return parser


def main(argv: list[str] | None = None) -> int:
    """Funcao principal da CLI."""
    parser = construir_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        executar_dry_run(caminho_config=args.config)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
