"""Carregamento e validacao das configuracoes operacionais do projeto."""

from pathlib import Path
from typing import Any

import yaml
from pyproj import CRS

PASTA_CV = Path("computer-vision")
CAMINHO_CONFIG_PADRAO = PASTA_CV / "configs/definitions.yaml"

CHAVES_OBRIGATORIAS = (
    "projeto",
    "territorio",
    "periodo",
    "unidade_de_contagem",
    "classes",
    "grade",
    "deduplicacao",
)


def carregar_definicoes(caminho: Path | str = CAMINHO_CONFIG_PADRAO) -> dict[str, Any]:
    """Carrega e valida o arquivo YAML de definicoes operacionais."""
    caminho_arquivo = Path(caminho)
    if not caminho_arquivo.exists():
        raise FileNotFoundError(f"Arquivo de configuracao nao encontrado: {caminho_arquivo}")

    with caminho_arquivo.open("r", encoding="utf-8") as f:
        dados = yaml.safe_load(f)

    if not isinstance(dados, dict):
        raise ValueError("O arquivo de definicoes deve conter um mapeamento YAML na raiz.")

    for chave in CHAVES_OBRIGATORIAS:
        if chave not in dados:
            raise ValueError(f"Chave obrigatoria ausente em definitions.yaml: {chave}")

    # Valida que os sistemas de referencia declarados sao reconhecidos pelo PROJ
    CRS.from_user_input(dados["projeto"]["crs_trabalho"])
    CRS.from_user_input(dados["projeto"]["crs_saida"])

    # Valida parametros numericos da grade municipal
    nucleo_m = dados["grade"]["nucleo_m"]
    sobreposicao_m = dados["grade"]["sobreposicao_m"]
    if nucleo_m <= 0 or sobreposicao_m < 0:
        raise ValueError("Parametros da grade invalidos: nucleo_m deve ser > 0 e sobreposicao_m >= 0.")

    return dados
