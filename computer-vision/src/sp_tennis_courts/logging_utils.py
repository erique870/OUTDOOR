"""Utilitarios de logging estruturado para rastreabilidade das execucoes."""

import logging
from datetime import datetime, timezone
from pathlib import Path


from sp_tennis_courts.config import PASTA_CV


def configurar_logger(
    nome: str = "sp_tennis_courts",
    diretorio_logs: Path | str = PASTA_CV / "logs",
) -> tuple[logging.Logger, Path]:
    """Configura logger com saida no terminal e em arquivo com timestamp UTC."""
    pasta_logs = Path(diretorio_logs)
    pasta_logs.mkdir(parents=True, exist_ok=True)

    carimbo = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    caminho_log = pasta_logs / f"execucao_{carimbo}.log"

    logger = logging.getLogger(nome)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formato = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )

    manipulador_arquivo = logging.FileHandler(caminho_log, encoding="utf-8")
    manipulador_arquivo.setFormatter(formato)

    manipulador_console = logging.StreamHandler()
    manipulador_console.setFormatter(formato)

    logger.addHandler(manipulador_arquivo)
    logger.addHandler(manipulador_console)

    return logger, caminho_log
