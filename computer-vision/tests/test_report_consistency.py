"""Testes de consistencia numerica entre os JSONs oficiais, figuras e o relatorio tecnico."""

import json
from pathlib import Path

from sp_tennis_courts.config import PASTA_CV


def _ler_json(caminho: Path) -> dict:
    return json.loads(caminho.read_text(encoding="utf-8"))


def _fmt_int(valor: int) -> str:
    """Formata inteiro com separador de milhar em pt-BR (ex.: 3175 -> '3.175')."""
    return f"{valor:,}".replace(",", ".")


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
    est = _ler_json(PASTA_CV / "outputs/municipal_estimate.json")
    piloto = _ler_json(PASTA_CV / "report/piloto_fontes.json")

    v1 = ablat["variantes"]["v1_alinhado_eixos"]
    v2 = ablat["variantes"]["v2_rotacionado"]
    v3 = ablat["variantes"]["v3_rotacionado_subdividido"]
    v4 = ablat["variantes"]["v4_rotacionado_subdividido_clip_aprovado"]

    esperados = [
        _fmt_int(osm["total_elementos_bbox"]),
        _fmt_int(osm["total_dentro_sp"]),
        _fmt_int(osm["por_status_cobertura"]["cobertura_desconhecida"]),
        _fmt_int(grid["total_blocos"]),
        _fmt_int(grid["blocos_com_osm"]),
        _fmt_int(grid["blocos_sem_osm"]),
        _fmt_int(splits["vazamento_espacial_vizinhos"]),
        _fmt_int(cov["total_blocos_alvo"]),
        str(cov["area_processada_km2"]).replace(".", ","),
        _fmt_int(det["total_deteccoes_brutas"]),
        _fmt_int(inv["total_inventario"]),
        _fmt_int(inv["por_classe_final"]["confirmada"]),
        _fmt_int(inv["por_classe_final"]["candidata"]),
        _fmt_int(inv["por_classe_final"]["incerta"]),
        _fmt_int(inv["por_classe_final"]["excluida"]),
        _fmt_int(inv["candidatos_osm_considerados"]),
        _fmt_int(verif["total_avaliados"]),
        str(verif["duracao_inferencia_s"]).replace(".", ","),
        _fmt_int(verif["por_classe_predita_clip"]["telhado_ou_edificio"]),
        _fmt_int(verif["apenas_osm_por_veredicto"]["aprovado_visual"]),
        _fmt_int(v1["total_propostas"]),
        _fmt_int(v2["total_propostas"]),
        _fmt_int(v3["total_propostas"]),
        _fmt_int(v4["total_propostas"]),
        str(v4["reducao_propostas_vs_v3_pct"]).replace(".", ","),
        _fmt_int(est["universo_estratos"]["total_blocos"]),
        str(piloto["resumo_medido"]["media_latencia_s"]).replace(".", ","),
    ]

    for valor in esperados:
        assert valor in relatorio, f"Valor '{valor}' esperado dos JSONs nao encontrado em relatorio_tecnico.md"

    for status_cov in cov.get("por_status", {}):
        assert status_cov in relatorio, f"Status de cobertura '{status_cov}' ausente em relatorio_tecnico.md"

    # Confirma existencia das figuras e evidencias referenciadas
    for rel_img in (
        "figuras/mapa_cobertura_sp.png",
        "figuras/ablacao_detector.png",
        "figuras/distribuicao_clip.png",
        "evidencias/caso_1_acerto_fora_osm.png",
        "evidencias/caso_2_confusao_filtrada_clip.png",
        "evidencias/caso_3_quadras_adjacentes_clube.png",
    ):
        assert rel_img in relatorio
        assert (PASTA_CV / "report" / rel_img).is_file()

    # Garante que nao ha afirmacao falsa de tempo de CPU onde foi tempo de relogio
    assert "de CPU" not in relatorio
