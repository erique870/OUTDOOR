"""Testes de consistencia numerica entre os JSONs oficiais e o relatorio tecnico."""

import json
from pathlib import Path

from sp_tennis_courts.config import PASTA_CV


def _ler_json(caminho: Path) -> dict:
    return json.loads(caminho.read_text(encoding="utf-8"))


def test_consistencia_numerica_relatorio_e_jsons() -> None:
    """Garante que os numeros citados no relatorio tecnico batem com os JSONs oficiais."""
    relatorio = (PASTA_CV / "report/relatorio_tecnico.md").read_text(encoding="utf-8")

    osm = _ler_json(PASTA_CV / "outputs/osm_baseline_summary.json")
    grid = _ler_json(PASTA_CV / "outputs/grid_summary.json")
    splits = _ler_json(PASTA_CV / "outputs/splits_summary.json")
    cov = _ler_json(PASTA_CV / "outputs/coverage_summary.json")
    det = _ler_json(PASTA_CV / "outputs/detector_summary.json")
    inv = _ler_json(PASTA_CV / "outputs/inventory_summary.json")
    verif = _ler_json(PASTA_CV / "outputs/verifier_summary.json")
    ablat = _ler_json(PASTA_CV / "outputs/ablation_summary.json")
    piloto = _ler_json(PASTA_CV / "report/piloto_fontes.json")

    v1 = ablat["variantes"]["v1_alinhado_eixos"]
    v2 = ablat["variantes"]["v2_rotacionado"]
    v3 = ablat["variantes"]["v3_rotacionado_subdividido"]
    v4 = ablat["variantes"]["v4_rotacionado_subdividido_clip_aprovado"]

    esperados = [
        str(osm["total_elementos_bbox"]),
        str(osm["total_dentro_sp"]),
        str(osm["por_status_cobertura"]["cobertura_desconhecida"]),
        "6.479" if grid["total_blocos"] == 6479 else str(grid["total_blocos"]),
        str(grid["blocos_com_osm"]),
        "6.205" if grid["blocos_sem_osm"] == 6205 else str(grid["blocos_sem_osm"]),
        str(splits["vazamento_espacial_vizinhos"]),
        str(cov["total_blocos_alvo"]),
        str(cov["area_processada_km2"]).replace(".", ","),
        str(det["total_deteccoes_brutas"]),
        str(inv["total_inventario"]),
        str(inv["por_classe_final"]["confirmada"]),
        str(inv["por_classe_final"]["candidata"]),
        str(inv["por_classe_final"]["incerta"]),
        str(inv["por_classe_final"]["excluida"]),
        str(inv["candidatos_osm_considerados"]),
        str(verif["total_avaliados"]),
        str(verif["duracao_inferencia_s"]).replace(".", ","),
        str(verif["por_classe_predita_clip"]["telhado_ou_edificio"]),
        str(verif["apenas_osm_por_veredicto"]["aprovado_visual"]),
        str(v1["total_propostas"]),
        str(v2["total_propostas"]),
        str(v3["total_propostas"]),
        str(v4["total_propostas"]),
        str(v4["reducao_propostas_vs_v3_pct"]).replace(".", ","),
        str(piloto["resumo_medido"]["media_latencia_s"]).replace(".", ","),
    ]

    for valor in esperados:
        assert valor in relatorio, f"Valor '{valor}' esperado dos JSONs nao encontrado em relatorio_tecnico.md"

    for status_cov in cov.get("por_status", {}):
        assert status_cov in relatorio, f"Status de cobertura '{status_cov}' ausente em relatorio_tecnico.md"

    # Garante que nao ha afirmacao falsa de tempo de CPU onde foi tempo de relogio
    assert "de CPU" not in relatorio
