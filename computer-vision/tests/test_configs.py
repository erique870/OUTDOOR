"""Testes de validacao para as definicoes operacionais em configs/definitions.yaml."""

from pyproj import CRS

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, carregar_definicoes


def test_carregar_definicoes_padrao() -> None:
    """Garante que o arquivo padrao carrega sem erros e possui os campos essenciais."""
    definicoes = carregar_definicoes(CAMINHO_CONFIG_PADRAO)

    assert definicoes["territorio"]["codigo_ibge"] == "3550308"
    assert definicoes["territorio"]["regra_divisa"] == "centroide_no_municipio"
    assert "confirmada" in definicoes["classes"]["validas"]
    assert "candidata" in definicoes["classes"]["validas"]
    assert "incerta" in definicoes["classes"]["validas"]
    assert "padel" in definicoes["classes"]["exclusoes_explicitas"]
    assert definicoes["periodo"]["campanha_oficial"] != "a_definir_no_piloto"


def test_crs_de_trabalho_eh_metrico() -> None:
    """Garante que o CRS de trabalho usa unidades em metros para calculos de area e distancia."""
    definicoes = carregar_definicoes(CAMINHO_CONFIG_PADRAO)
    crs_trabalho = CRS.from_user_input(definicoes["projeto"]["crs_trabalho"])

    assert crs_trabalho.is_projected
    assert crs_trabalho.axis_info[0].unit_name == "metre"
