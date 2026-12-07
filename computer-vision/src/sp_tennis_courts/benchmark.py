"""Benchmark automatico de concordancia com OSM e ablacao das variantes do detector."""

import argparse
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import geopandas as gpd
from PIL import Image

from sp_tennis_courts.audit import _parear_um_para_um
from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.detector import rodar_detector_em_lote
from sp_tennis_courts.logging_utils import configurar_logger
from sp_tennis_courts.neural_detector import CAMINHO_CHECKPOINT_V5, rodar_detector_v5_em_lote


def avaliar_contra_osm(
    gdf_osm_recorte: gpd.GeoDataFrame,
    gdf_pred: gpd.GeoDataFrame,
    iou_minimo: float = 0.30,
    dist_max_centroide_m: float = 6.0,
) -> dict[str, Any]:
    """Mede concordancia 1-a-1 das propostas visuais contra o subconjunto OSM nao coberto."""
    tp_osm, fp_fora_osm, fn_osm = _parear_um_para_um(
        gdf_ref=gdf_osm_recorte,
        gdf_pred=gdf_pred,
        iou_minimo=iou_minimo,
        dist_max_centroide_m=dist_max_centroide_m,
    )
    total_osm = int(len(gdf_osm_recorte))
    total_pred = int(len(gdf_pred))
    taxa_osm = round(tp_osm / total_osm, 4) if total_osm > 0 else None
    return {
        "total_osm_recorte": total_osm,
        "total_propostas": total_pred,
        "casamentos_osm": tp_osm,
        "omissoes_sobre_osm": fn_osm,
        "propostas_fora_osm": fp_fora_osm,
        "taxa_casamento_osm": taxa_osm,
    }


def executar_benchmark_ablacao(
    caminho_coverage: Path = PASTA_CV / "outputs/coverage.gpkg",
    caminho_osm: Path = PASTA_CV / "data/interim/osm_tennis_sp.geojson",
    caminho_verificado_clip: Path = PASTA_CV / "data/interim/inventario_verificado_clip.gpkg",
    caminho_verifier_summary: Path = PASTA_CV / "outputs/verifier_summary.json",
    caminho_detector_summary: Path = PASTA_CV / "outputs/detector_summary.json",
    destino_ablation: Path = PASTA_CV / "outputs/ablation_summary.json",
    caminho_config: Path = CAMINHO_CONFIG_PADRAO,
    incluir_v5: bool = False,
    caminho_checkpoint_v5: Path = CAMINHO_CHECKPOINT_V5,
    fn_pontuar_v5: Callable[[list[Image.Image]], list[tuple[float, float, float]]] | None = None,
) -> dict[str, Any]:
    """Executa ablacao comparando v1..v5 e filtragem zero-shot CLIP."""
    definicoes = carregar_definicoes(caminho_config)
    crs_trabalho = definicoes["projeto"]["crs_trabalho"]
    iou_min = float(definicoes["deduplicacao"]["iou_minimo_mesma_quadra"])
    dist_max = float(definicoes["deduplicacao"]["distancia_maxima_centroide_m"])

    cov = gpd.read_file(caminho_coverage).to_crs(crs_trabalho)
    validos = cov[cov["status_cobertura"].isin(["baixado", "em_cache"])].copy()
    area_coberta = validos.geometry.union_all() if not validos.empty else None

    osm = gpd.read_file(caminho_osm).to_crs(crs_trabalho)
    osm_nao_coberto = osm[osm["status_cobertura"] != "coberta_excluida"].copy()
    if area_coberta is not None and not osm_nao_coberto.empty:
        osm_recorte = osm_nao_coberto[osm_nao_coberto.geometry.centroid.within(area_coberta)].copy()
    else:
        osm_recorte = osm_nao_coberto.iloc[0:0].copy()

    with tempfile.TemporaryDirectory() as dir_tmp:
        tmp = Path(dir_tmp)
        gpkg_v1 = tmp / "det_v1.gpkg"
        gpkg_v2 = tmp / "det_v2.gpkg"
        gpkg_v3 = tmp / "det_v3.gpkg"

        t0 = time.perf_counter()
        rodar_detector_em_lote(
            caminho_coverage=caminho_coverage,
            destino_gpkg=gpkg_v1,
            destino_resumo=tmp / "resumo_v1.json",
            usar_rotacionado=False,
            subdividir_contiguos=False,
        )
        tempo_v1 = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        rodar_detector_em_lote(
            caminho_coverage=caminho_coverage,
            destino_gpkg=gpkg_v2,
            destino_resumo=tmp / "resumo_v2.json",
            usar_rotacionado=True,
            subdividir_contiguos=False,
        )
        tempo_v2 = round(time.perf_counter() - t1, 3)

        t2 = time.perf_counter()
        rodar_detector_em_lote(
            caminho_coverage=caminho_coverage,
            destino_gpkg=gpkg_v3,
            destino_resumo=tmp / "resumo_v3.json",
            usar_rotacionado=True,
            subdividir_contiguos=True,
        )
        tempo_v3 = round(time.perf_counter() - t2, 3)

        gdf_v1 = gpd.read_file(gpkg_v1).to_crs(crs_trabalho)
        gdf_v2 = gpd.read_file(gpkg_v2).to_crs(crs_trabalho)
        gdf_v3 = gpd.read_file(gpkg_v3).to_crs(crs_trabalho)

    metricas_v1 = avaliar_contra_osm(osm_recorte, gdf_v1, iou_min, dist_max)
    metricas_v1["tempo_relogio_s"] = tempo_v1

    metricas_v2 = avaliar_contra_osm(osm_recorte, gdf_v2, iou_min, dist_max)
    metricas_v2["tempo_relogio_s"] = tempo_v2

    metricas_v3 = avaliar_contra_osm(osm_recorte, gdf_v3, iou_min, dist_max)
    metricas_v3["tempo_relogio_s"] = tempo_v3

    variantes: dict[str, Any] = {
        "v1_alinhado_eixos": metricas_v1,
        "v2_rotacionado": metricas_v2,
        "v3_rotacionado_subdividido": metricas_v3,
    }

    if incluir_v5 and (fn_pontuar_v5 is not None or caminho_checkpoint_v5.is_file()):
        with tempfile.TemporaryDirectory() as dir_tmp_v5:
            gpkg_v5 = Path(dir_tmp_v5) / "det_v5.gpkg"
            t5 = time.perf_counter()
            rodar_detector_v5_em_lote(
                caminho_coverage=caminho_coverage,
                destino_gpkg=gpkg_v5,
                destino_resumo=Path(dir_tmp_v5) / "resumo_v5.json",
                caminho_checkpoint=caminho_checkpoint_v5,
                fn_pontuar_janelas=fn_pontuar_v5,
            )
            tempo_v5 = round(time.perf_counter() - t5, 3)
            gdf_v5 = gpd.read_file(gpkg_v5).to_crs(crs_trabalho)
        metricas_v5 = avaliar_contra_osm(osm_recorte, gdf_v5, iou_min, dist_max)
        metricas_v5["tempo_relogio_s"] = tempo_v5
        variantes["v5_neural_probe"] = metricas_v5

    if caminho_verificado_clip.exists():
        gdf_clip = gpd.read_file(caminho_verificado_clip).to_crs(crs_trabalho)
        visuais_aprov = gdf_clip[
            gdf_clip["origem"].isin(["apenas_visual", "osm_e_visual"])
            & (gdf_clip["veredicto_clip"] == "aprovado_visual")
        ].copy()
        visuais_aprov_ou_inc = gdf_clip[
            gdf_clip["origem"].isin(["apenas_visual", "osm_e_visual"])
            & gdf_clip["veredicto_clip"].isin(["aprovado_visual", "incerto_visual"])
        ].copy()

        tempo_clip = 0.0
        if caminho_verifier_summary.exists():
            res_clip = json.loads(caminho_verifier_summary.read_text(encoding="utf-8"))
            tempo_clip = float(res_clip.get("duracao_inferencia_s", 0.0))

        veio_da_v5 = False
        if caminho_detector_summary.exists():
            det_sum = json.loads(caminho_detector_summary.read_text(encoding="utf-8"))
            veio_da_v5 = det_sum.get("versao_detector") == "v5_neural_probe_clip"
        if not veio_da_v5 and "v5_neural_probe" in variantes and len(visuais_aprov) > metricas_v3["total_propostas"]:
            veio_da_v5 = True

        if veio_da_v5 and "v5_neural_probe" in variantes:
            base = variantes["v5_neural_probe"]
            chave_apr = "v5_neural_probe_clip_aprovado"
            chave_inc = "v5_neural_probe_clip_aprovado_ou_incerto"
            chave_red = "reducao_propostas_vs_v5_pct"
            adicionar_clip = True
        elif not veio_da_v5:
            base = metricas_v3
            chave_apr = "v4_rotacionado_subdividido_clip_aprovado"
            chave_inc = "v4_rotacionado_subdividido_clip_aprovado_ou_incerto"
            chave_red = "reducao_propostas_vs_v3_pct"
            adicionar_clip = True
        else:
            adicionar_clip = False

        if adicionar_clip:
            metricas_clip = avaliar_contra_osm(osm_recorte, visuais_aprov, iou_min, dist_max)
            metricas_clip["tempo_relogio_s"] = round(float(base["tempo_relogio_s"]) + tempo_clip, 3)
            if base["total_propostas"] > 0:
                metricas_clip[chave_red] = round(
                    100.0 * (1.0 - metricas_clip["total_propostas"] / base["total_propostas"]),
                    2,
                )

            metricas_clip_inc = avaliar_contra_osm(osm_recorte, visuais_aprov_ou_inc, iou_min, dist_max)
            metricas_clip_inc["tempo_relogio_s"] = round(float(base["tempo_relogio_s"]) + tempo_clip, 3)

            variantes[chave_apr] = metricas_clip
            variantes[chave_inc] = metricas_clip_inc

    resumo = {
        "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nota_metodologica": (
            "Concordancia medida contra candidatos OSM nao cobertos no recorte; "
            "nao substitui auditoria cega para medir omissoes fora do OSM."
        ),
        "blocos_avaliados": int(len(validos)),
        "variantes": variantes,
    }

    destino_ablation.parent.mkdir(parents=True, exist_ok=True)
    destino_ablation.write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return resumo


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para benchmark automatico de ablacao."""
    parser = argparse.ArgumentParser(description="Benchmark automatico de ablacao v1..v5.")
    parser.add_argument("--incluir-v5", action="store_true", help="Inclui o detector neural v5 na ablacao.")
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.benchmark")
    logger.info("Executando ablacao v1..v4%s...", " + v5 (neural)" if args.incluir_v5 else "")
    resumo = executar_benchmark_ablacao(incluir_v5=args.incluir_v5)
    for nome, vals in resumo["variantes"].items():
        logger.info(
            "%s -> propostas=%d, casamentos_osm=%d/%d (%.1f%%), fora_osm=%d, tempo=%.2fs",
            nome,
            vals["total_propostas"],
            vals["casamentos_osm"],
            vals["total_osm_recorte"],
            100.0 * (vals["taxa_casamento_osm"] or 0.0),
            vals["propostas_fora_osm"],
            vals["tempo_relogio_s"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
