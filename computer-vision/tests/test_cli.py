"""Testes de fumaca para a interface de linha de comando (CLI) e logging."""

from pathlib import Path

from sp_tennis_courts.cli import construir_parser, executar_dry_run, main
from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO


def test_executar_dry_run_gera_log(tmp_path: Path) -> None:
    """Garante que o modo dry-run valida a configuracao e cria o arquivo de log."""
    caminho_log = executar_dry_run(
        caminho_config=CAMINHO_CONFIG_PADRAO,
        diretorio_logs=tmp_path,
    )

    assert caminho_log.exists()
    conteudo = caminho_log.read_text(encoding="utf-8")
    assert "Iniciando verificacao do pipeline" in conteudo
    assert "3550308" in conteudo


def test_cli_main_sem_argumentos_retorna_zero() -> None:
    """Garante que chamar a CLI sem flags exibe ajuda e encerra com codigo 0."""
    assert main([]) == 0


def test_cli_aceita_flag_demo() -> None:
    """Garante que o parser reconhece a flag --demo."""
    args = construir_parser().parse_args(["--demo"])
    assert args.demo is True
