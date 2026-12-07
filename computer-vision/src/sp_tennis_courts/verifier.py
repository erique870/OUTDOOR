"""Verificador visual zero-shot (CLIP) em CPU para filtrar falsos positivos e auditar candidatos."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import geopandas as gpd
from PIL import Image

from sp_tennis_courts.audit import _mapa_para_pixel_bbox
from sp_tennis_courts.boundary import atualizar_manifesto
from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.logging_utils import configurar_logger
from sp_tennis_courts.reconcile import _carregar_revisoes, _mesclar_e_salvar_reviews

MODELO_CLIP_PADRAO = "openai/clip-vit-base-patch32"

PROMPTS_VERIFICACAO: dict[str, str] = {
    "quadra_tenis_descoberta": (
        "satellite aerial view of an outdoor uncovered tennis court with white court lines and net"
    ),
    "telhado_ou_edificio": "satellite aerial view of a red ceramic roof, building rooftop or house",
    "quadra_coberta": "satellite aerial view of an indoor covered sports hall roof or warehouse",
    "outro_esporte": "satellite aerial view of a soccer futsal field, basketball court or swimming pool",
    "vegetacao_ou_rua": "satellite aerial view of dense green trees, urban street or parking lot",
}


class ClassificadorZeroShotCLIP:
    """Wrapper leve para inferencia zero-shot com CLIP em CPU."""

    def __init__(self, nome_modelo: str = MODELO_CLIP_PADRAO) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self.nome_modelo = nome_modelo
        try:
            self.processor = CLIPProcessor.from_pretrained(nome_modelo, local_files_only=True)
            self.model = CLIPModel.from_pretrained(nome_modelo, local_files_only=True)
        except OSError:
            self.processor = CLIPProcessor.from_pretrained(nome_modelo)
            self.model = CLIPModel.from_pretrained(nome_modelo)
        self.model.eval()
        self.labels = list(PROMPTS_VERIFICACAO.keys())
        self.textos = [PROMPTS_VERIFICACAO[k] for k in self.labels]

    def pontuar_lote(self, imagens: list[Image.Image]) -> list[dict[str, float]]:
        """Retorna distribuicao de probabilidades por classe para uma lista de recortes PIL."""
        if not imagens:
            return []

        entradas = self.processor(
            text=self.textos,
            images=imagens,
            return_tensors="pt",
            padding=True,
        )
        with self._torch.no_grad():
            saidas = self.model(**entradas)
            probs = saidas.logits_per_image.softmax(dim=1).cpu().numpy()

        resultados: list[dict[str, float]] = []
        for linha in probs:
            resultados.append({label: round(float(p), 4) for label, p in zip(self.labels, linha)})
        return resultados


def extrair_recorte_candidato(
    geom: Any,
    caminho_tile: Path,
    janela_bbox: tuple[float, float, float, float],
    margem_m: float = 8.0,
) -> Image.Image:
    """Recorta a regiao ao redor de um candidato em EPSG:31983 com margem de contexto."""
    with Image.open(caminho_tile) as img:
        rgb = img.convert("RGB")
        largura_px, altura_px = rgb.size
        geom_com_margem = geom.buffer(margem_m) if geom.geom_type == "Point" else geom.envelope.buffer(margem_m)
        px1, py1, px2, py2 = _mapa_para_pixel_bbox(geom_com_margem, janela_bbox, largura_px, altura_px)

        x1 = max(0, int(round(min(px1, px2))))
        y1 = max(0, int(round(min(py1, py2))))
        x2 = min(largura_px, int(round(max(px1, px2))))
        y2 = min(altura_px, int(round(max(py1, py2))))
        if x2 <= x1 or y2 <= y1:
            return rgb.crop((0, 0, min(64, largura_px), min(64, altura_px)))
        return rgb.crop((x1, y1, x2, y2))


def decidir_veredicto_clip(
    probs: dict[str, float],
    limiar_aprovacao: float = 0.40,
    limiar_rejeicao: float = 0.25,
) -> tuple[str, str, float]:
    """Converte probabilidades CLIP em (veredicto_clip, classe_predita_clip, prob_tenis)."""
    classe_top = max(probs.items(), key=lambda item: item[1])[0]
    prob_tenis = float(probs.get("quadra_tenis_descoberta", 0.0))

    if classe_top == "quadra_tenis_descoberta" and prob_tenis >= limiar_aprovacao:
        return "aprovado_visual", classe_top, prob_tenis
    if prob_tenis < limiar_rejeicao and classe_top != "quadra_tenis_descoberta":
        return "rejeitado_visual", classe_top, prob_tenis
    return "incerto_visual", classe_top, prob_tenis


def _aplicar_veredicto_no_inventario(
    courts: gpd.GeoDataFrame,
    veredictos: list[str],
    classes_top: list[str],
    probs_tenis: list[float],
    revisoes_humanas: dict[str, tuple[str, str]],
) -> gpd.GeoDataFrame:
    """Anexa colunas CLIP ao inventario e atualiza classe_final sem sobrescrever revisoes humanas."""
    gdf = courts.copy()
    gdf["veredicto_clip"] = veredictos
    gdf["classe_predita_clip"] = classes_top
    gdf["prob_tenis_clip"] = probs_tenis

    if "classe_final" not in gdf.columns:
        gdf["classe_final"] = gdf["classe_inicial"] if "classe_inicial" in gdf.columns else "candidata"
    if "motivo" not in gdf.columns:
        gdf["motivo"] = ""

    novas_classes: list[str] = []
    novos_motivos: list[str] = []
    for _, row in gdf.iterrows():
        cid = str(row.get("court_id", ""))
        classe_atual = str(row.get("classe_final", "candidata"))
        motivo_atual = str(row.get("motivo", ""))
        origem = str(row.get("origem", ""))
        veredicto = str(row.get("veredicto_clip", "sem_recorte"))
        classe_top = str(row.get("classe_predita_clip", ""))

        # Preserva decisoes humanas explicitas em reviews.csv
        if cid and cid in revisoes_humanas:
            novas_classes.append(revisoes_humanas[cid][0])
            novos_motivos.append(revisoes_humanas[cid][1])
            continue

        if origem == "apenas_visual" and veredicto == "rejeitado_visual":
            novas_classes.append("excluida")
            novos_motivos.append(f"rejeitado_clip_{classe_top}" if classe_top else "rejeitado_clip")
        elif origem == "apenas_visual" and veredicto == "incerto_visual":
            novas_classes.append("incerta")
            novos_motivos.append(f"incerto_clip_{classe_top}" if classe_top else "incerto_clip")
        elif origem in {"apenas_osm", "osm_e_visual"} and veredicto == "rejeitado_visual" and classe_atual == "candidata":
            novas_classes.append("incerta")
            novos_motivos.append(f"conflito_clip_osm_{classe_top}" if classe_top else "conflito_clip_osm")
        else:
            novas_classes.append(classe_atual)
            novos_motivos.append(motivo_atual)

    gdf["classe_final"] = novas_classes
    gdf["motivo"] = novos_motivos
    return gdf


def verificar_candidatos(
    caminho_courts: Path = PASTA_CV / "outputs/courts.geojson",
    caminho_coverage: Path = PASTA_CV / "outputs/coverage.gpkg",
    destino_gpkg: Path = PASTA_CV / "data/interim/inventario_verificado_clip.gpkg",
    destino_resumo: Path = PASTA_CV / "outputs/verifier_summary.json",
    caminho_config: Path = CAMINHO_CONFIG_PADRAO,
    caminho_manifesto: Path = PASTA_CV / "data/manifest.json",
    nome_modelo: str = MODELO_CLIP_PADRAO,
    tamanho_lote: int = 32,
    fn_pontuar: Callable[[list[Image.Image]], list[dict[str, float]]] | None = None,
    atualizar_courts: bool = True,
    caminho_reviews: Path | None = None,
    caminho_inventory_summary: Path | None = None,
) -> dict[str, Any]:
    """Aplica verificacao zero-shot CLIP sobre todos os candidatos do inventario no recorte."""
    definicoes = carregar_definicoes(caminho_config)
    crs_trabalho = definicoes["projeto"]["crs_trabalho"]
    crs_saida = definicoes["projeto"]["crs_saida"]

    courts = gpd.read_file(caminho_courts).to_crs(crs_trabalho)
    cov = gpd.read_file(caminho_coverage).to_crs(crs_trabalho)
    cov_validos = cov[cov["status_cobertura"].isin(["baixado", "em_cache"])].copy()

    if fn_pontuar is None:
        classificador = ClassificadorZeroShotCLIP(nome_modelo=nome_modelo)
        fn_pontuar = classificador.pontuar_lote

    # Mapeia cada candidato ao bloco cujo nucleo contem seu centroide
    recortes: list[Image.Image] = []
    indices_validos: list[int] = []

    for idx, row in courts.iterrows():
        centro = row["geometry"].centroid
        bloco_match = cov_validos[cov_validos.geometry.contains(centro)]
        if bloco_match.empty:
            bloco_match = cov_validos[cov_validos.geometry.intersects(row["geometry"])]
        if bloco_match.empty:
            continue

        bloco = bloco_match.iloc[0]
        raw_arq = str(bloco.get("arquivo_tile") or "").strip()
        if not raw_arq or not Path(raw_arq).is_file():
            continue

        jbox = (
            float(bloco["janela_minx"]),
            float(bloco["janela_miny"]),
            float(bloco["janela_maxx"]),
            float(bloco["janela_maxy"]),
        )
        recorte = extrair_recorte_candidato(row["geometry"], Path(raw_arq), jbox)
        recortes.append(recorte)
        indices_validos.append(int(idx))

    inicio = time.perf_counter()
    todas_probs: list[dict[str, float]] = []
    for i in range(0, len(recortes), tamanho_lote):
        todas_probs.extend(fn_pontuar(recortes[i : i + tamanho_lote]))
    duracao_s = round(time.perf_counter() - inicio, 3)

    veredictos: list[str] = ["sem_recorte"] * len(courts)
    classes_top: list[str] = [""] * len(courts)
    probs_tenis: list[float] = [0.0] * len(courts)

    for idx_df, probs in zip(indices_validos, todas_probs):
        veredicto, classe_top, prob_t = decidir_veredicto_clip(probs)
        veredictos[idx_df] = veredicto
        classes_top[idx_df] = classe_top
        probs_tenis[idx_df] = round(prob_t, 4)

    revisoes_humanas = _carregar_revisoes(caminho_reviews) if caminho_reviews is not None else {}
    gdf_verif = _aplicar_veredicto_no_inventario(
        courts=courts,
        veredictos=veredictos,
        classes_top=classes_top,
        probs_tenis=probs_tenis,
        revisoes_humanas=revisoes_humanas,
    )

    destino_gpkg.parent.mkdir(parents=True, exist_ok=True)
    gdf_verif.to_file(destino_gpkg, driver="GPKG")

    if atualizar_courts:
        gdf_verif.to_crs(crs_saida).to_file(caminho_courts, driver="GeoJSON")

    if caminho_reviews is not None and not gdf_verif.empty:
        ordem_veredicto = {"aprovado_visual": 0, "incerto_visual": 1, "rejeitado_visual": 2, "sem_recorte": 3}
        gdf_para_reviews = gdf_verif.copy()
        gdf_para_reviews["_prio_v"] = gdf_para_reviews["veredicto_clip"].map(ordem_veredicto).fillna(4)
        gdf_para_reviews = gdf_para_reviews.sort_values(
            ["_prio_v", "prob_tenis_clip"],
            ascending=[True, False],
        ).drop(columns=["_prio_v"])
        _mesclar_e_salvar_reviews(gdf_para_reviews, caminho_reviews, revisoes_humanas)

    if caminho_inventory_summary is not None and caminho_inventory_summary.exists():
        inv_res = json.loads(caminho_inventory_summary.read_text(encoding="utf-8"))
        inv_res["por_classe_final"] = {
            str(k): int(v) for k, v in gdf_verif["classe_final"].value_counts().to_dict().items()
        }
        inv_res["verificacao_clip_aplicada"] = True
        caminho_inventory_summary.write_text(
            json.dumps(inv_res, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    por_veredicto = gdf_verif["veredicto_clip"].value_counts().to_dict() if not gdf_verif.empty else {}
    por_classe = gdf_verif["classe_predita_clip"].value_counts().to_dict() if not gdf_verif.empty else {}

    apenas_osm = gdf_verif[gdf_verif["origem"] == "apenas_osm"] if "origem" in gdf_verif.columns else gdf_verif.iloc[0:0]
    visuais = (
        gdf_verif[gdf_verif["origem"].isin(["apenas_visual", "osm_e_visual"])]
        if "origem" in gdf_verif.columns
        else gdf_verif
    )

    resumo = {
        "data_execucao_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "modelo": nome_modelo,
        "total_avaliados": len(indices_validos),
        "duracao_inferencia_s": duracao_s,
        "por_veredicto_clip": {str(k): int(v) for k, v in por_veredicto.items()},
        "por_classe_predita_clip": {str(k): int(v) for k, v in por_classe.items() if k},
        "visuais_por_veredicto": {
            str(k): int(v) for k, v in visuais["veredicto_clip"].value_counts().to_dict().items()
        }
        if not visuais.empty
        else {},
        "apenas_osm_por_veredicto": {
            str(k): int(v) for k, v in apenas_osm["veredicto_clip"].value_counts().to_dict().items()
        }
        if not apenas_osm.empty
        else {},
        "arquivo_verificado": str(destino_gpkg),
    }

    destino_resumo.parent.mkdir(parents=True, exist_ok=True)
    destino_resumo.write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    atualizar_manifesto(
        "modelo_verificador_clip",
        {
            "fonte": "Hugging Face Hub (zero-shot)",
            "modelo_id": nome_modelo,
            "data_execucao_utc": resumo["data_execucao_utc"],
            "prompts": PROMPTS_VERIFICACAO,
        },
        caminho_manifesto=caminho_manifesto,
    )
    return resumo


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para verificacao zero-shot CLIP em CPU."""
    parser = argparse.ArgumentParser(description="Verifica candidatos com modelo zero-shot CLIP em CPU.")
    parser.add_argument("--modelo", default=MODELO_CLIP_PADRAO, help="ID do modelo CLIP no Hugging Face.")
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.verifier")
    logger.info("Executando verificador zero-shot CLIP (%s)...", args.modelo)
    resumo = verificar_candidatos(
        nome_modelo=args.modelo,
        caminho_reviews=PASTA_CV / "outputs/reviews.csv",
        caminho_inventory_summary=PASTA_CV / "outputs/inventory_summary.json",
    )
    logger.info(
        "Verificacao concluida (%d candidatos em %.2fs): veredictos=%s",
        resumo["total_avaliados"],
        resumo["duracao_inferencia_s"],
        resumo["por_veredicto_clip"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
