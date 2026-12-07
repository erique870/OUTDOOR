"""Conciliacao entre cadastro OSM e deteccoes visuais, deduplicacao e revisao."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.logging_utils import configurar_logger


def gerar_court_id_estavel(geom: Any) -> str:
    """Gera identificador deterministico a partir do centroide arredondado em EPSG:31983."""
    centro = geom.centroid
    chave = f"{centro.x:.1f}:{centro.y:.1f}"
    resumo = hashlib.sha1(chave.encode("utf-8")).hexdigest()[:8].upper()
    return f"SP_Q_{resumo}"


def _mesma_quadra_fisica(
    geom_a: Any,
    geom_b: Any,
    iou_minimo: float,
    dist_max_centroide_m: float,
) -> bool:
    """Decide se duas geometrias representam a mesma quadra fisica."""
    dist_centroide = float(geom_a.centroid.distance(geom_b.centroid))
    if dist_centroide <= dist_max_centroide_m:
        return True

    if geom_a.geom_type in {"Polygon", "MultiPolygon"} and geom_b.geom_type in {"Polygon", "MultiPolygon"}:
        inter = float(geom_a.intersection(geom_b).area)
        if inter > 0.0:
            uniao = float(geom_a.union(geom_b).area)
            if uniao > 0.0 and (inter / uniao) >= iou_minimo:
                return True
    elif geom_a.geom_type == "Point" and geom_b.geom_type in {"Polygon", "MultiPolygon"}:
        return bool(geom_a.within(geom_b.buffer(3.0)))
    elif geom_b.geom_type == "Point" and geom_a.geom_type in {"Polygon", "MultiPolygon"}:
        return bool(geom_b.within(geom_a.buffer(3.0)))

    return False


def _carregar_linhas_reviews(caminho_reviews: Path) -> list[dict[str, str]]:
    """Le todas as linhas existentes de reviews.csv."""
    if not caminho_reviews.exists():
        return []
    with caminho_reviews.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _carregar_revisoes(caminho_reviews: Path) -> dict[str, tuple[str, str]]:
    """Carrega decisoes humanas reaplicaveis de reviews.csv (court_id -> (classe, motivo))."""
    revisoes: dict[str, tuple[str, str]] = {}
    for linha in _carregar_linhas_reviews(caminho_reviews):
        cid = str(linha.get("court_id", "")).strip()
        classe_rev = str(linha.get("classe_revisada", "")).strip()
        motivo_rev = str(linha.get("motivo_revisao", "")).strip()
        if cid and classe_rev:
            revisoes[cid] = (classe_rev, motivo_rev or "revisao_humana")
    return revisoes


def _mesclar_e_salvar_reviews(
    gdf_inventario: gpd.GeoDataFrame,
    caminho_reviews: Path,
    revisoes_existentes: dict[str, tuple[str, str]],
) -> None:
    """Mescla novos candidatos em reviews.csv preservando decisoes humanas (inclusive fora do recorte)."""
    linhas_anteriores = _carregar_linhas_reviews(caminho_reviews)
    caminho_reviews.parent.mkdir(parents=True, exist_ok=True)
    campos = [
        "court_id",
        "origem",
        "classe_inicial",
        "classe_revisada",
        "motivo_revisao",
        "tile_id",
        "osm_id",
        "confianca",
        "veredicto_clip",
        "classe_predita_clip",
        "prob_tenis_clip",
    ]
    linhas_saida: list[dict[str, Any]] = []
    ids_presentes: set[str] = set()

    for _, row in gdf_inventario.iterrows():
        cid = str(row["court_id"])
        rev = revisoes_existentes.get(cid)
        classe_atual = str(row.get("classe_final", row["classe_inicial"]))
        # Candidatos visuais ja descartados pelo CLIP nao precisam entrar na fila pendente,
        # a menos que ja tenham decisao humana registrada.
        if rev is None and classe_atual == "excluida":
            continue

        precisa_revisao = (
            rev is not None
            or classe_atual in {"incerta", "candidata"}
            or row["origem"] in {"apenas_visual", "apenas_osm"}
        )
        if not precisa_revisao:
            continue

        ids_presentes.add(cid)
        linhas_saida.append(
            {
                "court_id": cid,
                "origem": row["origem"],
                "classe_inicial": row["classe_inicial"],
                "classe_revisada": rev[0] if rev is not None else "",
                "motivo_revisao": rev[1] if rev is not None else "",
                "tile_id": row.get("tile_id", ""),
                "osm_id": row.get("osm_id", ""),
                "confianca": row.get("confianca", ""),
                "veredicto_clip": row.get("veredicto_clip", ""),
                "classe_predita_clip": row.get("classe_predita_clip", ""),
                "prob_tenis_clip": row.get("prob_tenis_clip", ""),
            }
        )

    # Preserva revisoes humanas ja preenchidas para IDs fora do recorte atual
    for linha in linhas_anteriores:
        cid_ant = str(linha.get("court_id", "")).strip()
        cls_rev_ant = str(linha.get("classe_revisada", "")).strip()
        if cid_ant and cls_rev_ant and cid_ant not in ids_presentes:
            ids_presentes.add(cid_ant)
            linhas_saida.append({campo: linha.get(campo, "") for campo in campos})

    with caminho_reviews.open("w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(linhas_saida)


def conciliar_e_deduplicar(
    gdf_visual: gpd.GeoDataFrame,
    gdf_osm: gpd.GeoDataFrame,
    iou_minimo: float = 0.30,
    dist_max_centroide_m: float = 6.0,
    caminho_reviews: Path | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Deduplica deteccoes visuais, concilia com OSM e preserva quadras contiguas."""
    crs_trabalho = gdf_visual.crs or gdf_osm.crs or "EPSG:31983"

    # 1) Deduplicacao intra-visual (mantem a deteccao de maior confianca por cluster)
    visuais_ordenados = (
        gdf_visual.sort_values("confianca", ascending=False).reset_index(drop=True)
        if not gdf_visual.empty
        else gdf_visual.copy()
    )
    visuais_unicos: list[dict[str, Any]] = []
    for _, det in visuais_ordenados.iterrows():
        geom = det["geometry"]
        duplicado = any(
            _mesma_quadra_fisica(geom, item["geometry"], iou_minimo, dist_max_centroide_m)
            for item in visuais_unicos
        )
        if not duplicado:
            visuais_unicos.append(det.to_dict())

    # 2) Conciliacao com candidatos OSM
    osm_usados: set[int] = set()
    inventario: list[dict[str, Any]] = []

    for det in visuais_unicos:
        geom_det = det["geometry"]
        confianca = float(det.get("confianca", 0.0))
        match_idx: int | None = None
        match_osm: Any = None

        for idx_osm, row_osm in gdf_osm.iterrows():
            if int(idx_osm) in osm_usados:
                continue
            if _mesma_quadra_fisica(geom_det, row_osm["geometry"], iou_minimo, dist_max_centroide_m):
                match_idx = int(idx_osm)
                match_osm = row_osm
                break

        if match_idx is not None:
            osm_usados.add(match_idx)
            status_osm = str(match_osm.get("status_cobertura", "cobertura_desconhecida"))
            if status_osm == "coberta_excluida":
                classe_ini = "excluida"
                motivo = "conflito_osm_coberta"
            elif status_osm == "descoberta_provavel":
                classe_ini = "confirmada"
                motivo = "osm_descoberta_e_visual"
            else:
                classe_ini = "candidata"
                motivo = f"osm_{status_osm}_e_visual"
            inventario.append(
                {
                    "origem": "osm_e_visual",
                    "classe_inicial": classe_ini,
                    "motivo": motivo,
                    "tile_id": str(det.get("tile_id", "")),
                    "osm_id": str(match_osm.get("osm_id", "")),
                    "confianca": round(confianca, 3),
                    "area_m2": round(float(geom_det.area), 2),
                    "geometry": geom_det,
                }
            )
        else:
            classe_ini = "candidata" if confianca >= 0.65 else "incerta"
            motivo = "deteccao_visual_nao_revisada" if classe_ini == "candidata" else "deteccao_visual_baixa_confianca"
            inventario.append(
                {
                    "origem": "apenas_visual",
                    "classe_inicial": classe_ini,
                    "motivo": motivo,
                    "tile_id": str(det.get("tile_id", "")),
                    "osm_id": "",
                    "confianca": round(confianca, 3),
                    "area_m2": round(float(geom_det.area), 2),
                    "geometry": geom_det,
                }
            )

    # 3) Candidatos OSM nao detectados visualmente
    for idx_osm, row_osm in gdf_osm.iterrows():
        if int(idx_osm) in osm_usados:
            continue
        status_osm = str(row_osm.get("status_cobertura", "cobertura_desconhecida"))
        if status_osm == "coberta_excluida":
            continue
        classe_ini = "confirmada" if status_osm == "descoberta_provavel" else "incerta"
        inventario.append(
            {
                "origem": "apenas_osm",
                "classe_inicial": classe_ini,
                "motivo": f"apenas_cadastro_{status_osm}",
                "tile_id": "",
                "osm_id": str(row_osm.get("osm_id", "")),
                "confianca": None,
                "area_m2": round(float(row_osm["geometry"].area), 2),
                "geometry": row_osm["geometry"],
            }
        )

    if inventario:
        gdf_inv = gpd.GeoDataFrame(inventario, geometry="geometry", crs=crs_trabalho)
        gdf_inv["_cx"] = gdf_inv.geometry.centroid.x.round(1)
        gdf_inv["_cy"] = gdf_inv.geometry.centroid.y.round(1)
        gdf_inv = gdf_inv.sort_values(["_cx", "_cy", "origem"]).drop(columns=["_cx", "_cy"]).reset_index(drop=True)

        ids_unicos: list[str] = []
        vistos: dict[str, int] = {}
        for geom in gdf_inv.geometry:
            base_id = gerar_court_id_estavel(geom)
            cont = vistos.get(base_id, 0) + 1
            vistos[base_id] = cont
            ids_unicos.append(base_id if cont == 1 else f"{base_id}_{cont}")
        gdf_inv.insert(0, "court_id", ids_unicos)
    else:
        gdf_inv = gpd.GeoDataFrame(
            columns=["court_id", "origem", "classe_inicial", "motivo", "tile_id", "osm_id", "confianca", "area_m2", "geometry"],
            geometry="geometry",
            crs=crs_trabalho,
        )

    # 4) Aplica revisoes humanas reaplicaveis sem apagar classe_inicial
    revisoes = _carregar_revisoes(caminho_reviews) if caminho_reviews is not None else {}
    classes_finais: list[str] = []
    motivos_finais: list[str] = []
    for _, row in gdf_inv.iterrows():
        cid = str(row["court_id"])
        if cid in revisoes:
            cls_rev, mot_rev = revisoes[cid]
            classes_finais.append(cls_rev)
            motivos_finais.append(mot_rev)
        else:
            classes_finais.append(str(row["classe_inicial"]))
            motivos_finais.append(str(row["motivo"]))

    gdf_inv["classe_final"] = classes_finais
    gdf_inv["motivo"] = motivos_finais

    if caminho_reviews is not None:
        _mesclar_e_salvar_reviews(gdf_inv, caminho_reviews, revisoes)

    resumo = {
        "deteccoes_visuais_brutas": int(len(gdf_visual)),
        "deteccoes_visuais_unicas": int(len(visuais_unicos)),
        "candidatos_osm_considerados": int(len(gdf_osm[gdf_osm["status_cobertura"] != "coberta_excluida"]))
        if not gdf_osm.empty
        else 0,
        "total_inventario": int(len(gdf_inv)),
        "por_classe_final": {str(k): int(v) for k, v in gdf_inv["classe_final"].value_counts().to_dict().items()}
        if not gdf_inv.empty
        else {},
        "por_origem": {str(k): int(v) for k, v in gdf_inv["origem"].value_counts().to_dict().items()}
        if not gdf_inv.empty
        else {},
    }
    return gdf_inv, resumo


def executar_reconciliacao(
    caminho_deteccoes: Path = PASTA_CV / "data/interim/deteccoes_brutas.gpkg",
    caminho_osm: Path = PASTA_CV / "data/interim/osm_tennis_sp.geojson",
    caminho_coverage: Path = PASTA_CV / "outputs/coverage.gpkg",
    destino_courts_geojson: Path = PASTA_CV / "outputs/courts.geojson",
    destino_reviews: Path = PASTA_CV / "outputs/reviews.csv",
    destino_resumo: Path = PASTA_CV / "outputs/inventory_summary.json",
    caminho_config: Path = CAMINHO_CONFIG_PADRAO,
    escopo: str = "cobertura",
) -> dict[str, Any]:
    """Carrega insumos, concilia no CRS de trabalho e publica courts.geojson."""
    definicoes = carregar_definicoes(caminho_config)
    crs_trabalho = definicoes["projeto"]["crs_trabalho"]
    crs_saida = definicoes["projeto"]["crs_saida"]
    iou_min = float(definicoes["deduplicacao"]["iou_minimo_mesma_quadra"])
    dist_max = float(definicoes["deduplicacao"]["distancia_maxima_centroide_m"])

    gdf_visual = (
        gpd.read_file(caminho_deteccoes).to_crs(crs_trabalho)
        if caminho_deteccoes.exists()
        else gpd.GeoDataFrame(columns=["tile_id", "confianca", "geometry"], geometry="geometry", crs=crs_trabalho)
    )
    gdf_osm = (
        gpd.read_file(caminho_osm).to_crs(crs_trabalho)
        if caminho_osm.exists()
        else gpd.GeoDataFrame(columns=["osm_id", "status_cobertura", "geometry"], geometry="geometry", crs=crs_trabalho)
    )

    if escopo == "cobertura" and caminho_coverage.exists() and not gdf_osm.empty:
        cov = gpd.read_file(caminho_coverage).to_crs(crs_trabalho)
        validos = cov[cov["status_cobertura"].isin(["baixado", "em_cache"])]
        if not validos.empty:
            area_coberta = validos.geometry.union_all()
            gdf_osm = gdf_osm[gdf_osm.geometry.centroid.within(area_coberta)].copy()

    gdf_inv, resumo = conciliar_e_deduplicar(
        gdf_visual=gdf_visual,
        gdf_osm=gdf_osm,
        iou_minimo=iou_min,
        dist_max_centroide_m=dist_max,
        caminho_reviews=destino_reviews,
    )

    destino_courts_geojson.parent.mkdir(parents=True, exist_ok=True)
    gdf_inv.to_crs(crs_saida).to_file(destino_courts_geojson, driver="GeoJSON")

    resumo_completo = {
        "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "escopo": escopo,
        **resumo,
        "arquivo_courts": str(destino_courts_geojson),
        "arquivo_reviews": str(destino_reviews),
    }
    destino_resumo.parent.mkdir(parents=True, exist_ok=True)
    destino_resumo.write_text(json.dumps(resumo_completo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return resumo_completo


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para conciliacao e deduplicacao do inventario."""
    parser = argparse.ArgumentParser(description="Concilia OSM e deteccoes visuais em inventario unico.")
    parser.add_argument(
        "--escopo",
        default="cobertura",
        choices=["cobertura", "municipio"],
        help="cobertura: restringe OSM aos blocos processados; municipio: inclui todo o OSM de SP.",
    )
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.reconcile")
    logger.info("Iniciando conciliacao e deduplicacao (escopo=%s)...", args.escopo)
    resumo = executar_reconciliacao(escopo=args.escopo)
    logger.info(
        "Inventario gerado: total=%d, classes=%s, origens=%s",
        resumo["total_inventario"],
        resumo["por_classe_final"],
        resumo["por_origem"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
