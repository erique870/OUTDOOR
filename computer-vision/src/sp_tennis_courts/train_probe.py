"""Treino e validacao (exclusivamente no split dev) da cabeca neural v5 sobre embeddings CLIP."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.logging_utils import configurar_logger
from sp_tennis_courts.verifier import MODELO_CLIP_PADRAO, PROMPTS_VERIFICACAO


class ProbeQuadraTenis(nn.Module):
    """MLP leve sobre embeddings L2-normalizados do CLIP (512-d) para triagem urbana em SP."""

    def __init__(self, dim_entrada: int = 512, dim_oculta: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(dim_entrada, dim_oculta),
            nn.LayerNorm(dim_oculta),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_oculta, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rede(x).squeeze(-1)


def carregar_clip_local_ou_hub(nome_modelo: str = MODELO_CLIP_PADRAO) -> tuple[CLIPModel, CLIPProcessor]:
    """Carrega CLIP priorizando cache local para evitar retentativas de rede offline."""
    try:
        model = CLIPModel.from_pretrained(nome_modelo, local_files_only=True)
        proc = CLIPProcessor.from_pretrained(nome_modelo, local_files_only=True)
    except OSError:
        model = CLIPModel.from_pretrained(nome_modelo)
        proc = CLIPProcessor.from_pretrained(nome_modelo)
    model.eval()
    return model, proc


def extrair_embeddings_e_prompts(
    imagens: list[Image.Image],
    model: CLIPModel,
    proc: CLIPProcessor,
    tamanho_lote: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrai embeddings visuais L2-normalizados (N, 512) e prob zero-shot (N,) da classe tenis."""
    if not imagens:
        return np.zeros((0, 512), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    textos = [PROMPTS_VERIFICACAO[k] for k in PROMPTS_VERIFICACAO]
    with torch.no_grad():
        txt_in = proc(text=textos, return_tensors="pt", padding=True)
        txt_feat = model.text_projection(model.text_model(**txt_in).pooler_output)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
        escala = model.logit_scale.exp()

    embeds_lista: list[np.ndarray] = []
    probs_lista: list[np.ndarray] = []
    for i in range(0, len(imagens), tamanho_lote):
        lote = imagens[i : i + tamanho_lote]
        inp = proc(images=lote, return_tensors="pt")
        with torch.no_grad():
            im_feat = model.visual_projection(model.vision_model(**inp).pooler_output)
            im_feat = im_feat / im_feat.norm(dim=-1, keepdim=True)
            probs = (escala * (im_feat @ txt_feat.T)).softmax(dim=-1)[:, 0]
        embeds_lista.append(im_feat.cpu().numpy().astype(np.float32))
        probs_lista.append(probs.cpu().numpy().astype(np.float32))

    return np.concatenate(embeds_lista, axis=0), np.concatenate(probs_lista, axis=0)


def treinar_modelo_probe(
    embeddings: np.ndarray,
    rotulos: np.ndarray,
    grupos: np.ndarray | None = None,
    epocas: int = 60,
    lr: float = 2e-3,
    semente: int = 42,
) -> tuple[ProbeQuadraTenis, dict[str, Any]]:
    """Treina ProbeQuadraTenis com balanceamento de classes e avalia CV por grupo de tile."""
    torch.manual_seed(semente)
    np.random.seed(semente)

    metricas_cv: dict[str, Any] = {}
    if grupos is not None and len(np.unique(grupos)) >= 3:
        grupos_unicos = np.unique(grupos)
        n_folds = min(5, len(grupos_unicos))
        folds = np.array_split(grupos_unicos, n_folds)
        preds_oof = np.zeros(len(rotulos), dtype=np.float32)

        for grupos_val in folds:
            mask_val = np.isin(grupos, grupos_val)
            mask_tr = ~mask_val
            if rotulos[mask_tr].sum() == 0 or (len(rotulos[mask_tr]) - rotulos[mask_tr].sum()) == 0:
                continue
            m_fold = _ajustar_um_modelo(
                embeddings[mask_tr], rotulos[mask_tr], epocas=epocas, lr=lr, semente=semente
            )
            with torch.no_grad():
                preds_oof[mask_val] = torch.sigmoid(
                    m_fold(torch.from_numpy(embeddings[mask_val]))
                ).numpy()

        y_true = rotulos.astype(int)
        y_pred = (preds_oof >= 0.5).astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        metricas_cv = {
            "n_folds_tile": n_folds,
            "tp_oof": tp,
            "fp_oof": fp,
            "fn_oof": fn,
            "precisao_oof": round(prec, 4),
            "revocacao_oof": round(rec, 4),
            "f1_oof": round(f1, 4),
        }

    modelo_final = _ajustar_um_modelo(embeddings, rotulos, epocas=epocas, lr=lr, semente=semente)
    return modelo_final, metricas_cv


def _ajustar_um_modelo(
    embeddings: np.ndarray,
    rotulos: np.ndarray,
    epocas: int,
    lr: float,
    semente: int,
) -> ProbeQuadraTenis:
    """Executa otimizacao AdamW deterministica com pos_weight para desbalanceamento."""
    torch.manual_seed(semente)
    modelo = ProbeQuadraTenis(dim_entrada=int(embeddings.shape[1]))
    x_t = torch.from_numpy(embeddings.astype(np.float32))
    y_t = torch.from_numpy(rotulos.astype(np.float32))

    n_pos = max(1.0, float((rotulos == 1).sum()))
    n_neg = max(1.0, float((rotulos == 0).sum()))
    pos_weight = torch.tensor([min(8.0, n_neg / n_pos)], dtype=torch.float32)

    criterio = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    otim = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-2)

    modelo.train()
    for _ in range(epocas):
        otim.zero_grad()
        logits = modelo(x_t)
        loss = criterio(logits, y_t)
        loss.backward()
        otim.step()

    modelo.eval()
    return modelo


def _recortar_patch(img: Image.Image, jbox: tuple[float, float, float, float], cx: float, cy: float, lado_m: float = 56.0) -> Image.Image:
    """Recorta janela quadrada centrada em (cx, cy) para o detector v5."""
    w, h = img.size
    res_x = (jbox[2] - jbox[0]) / float(w)
    res_y = (jbox[3] - jbox[1]) / float(h)
    meio = lado_m / 2.0
    x1 = max(0, int(round((cx - meio - jbox[0]) / res_x)))
    x2 = min(w, int(round((cx + meio - jbox[0]) / res_x)))
    y1 = max(0, int(round((jbox[3] - (cy + meio)) / res_y)))
    y2 = min(h, int(round((jbox[3] - (cy - meio)) / res_y)))
    if x2 <= x1 or y2 <= y1:
        return img.crop((0, 0, min(64, w), min(64, h)))
    return img.crop((x1, y1, x2, y2))


def construir_dataset_dev(
    caminho_coverage: Path = PASTA_CV / "outputs/coverage.gpkg",
    caminho_osm: Path = PASTA_CV / "data/interim/osm_tennis_sp.geojson",
    caminho_verificado: Path = PASTA_CV / "data/interim/inventario_verificado_clip.gpkg",
    caminho_config: Path = CAMINHO_CONFIG_PADRAO,
    semente: int = 42,
) -> tuple[list[Image.Image], np.ndarray, np.ndarray, list[str]]:
    """Constroi amostras positivas (com augmentacao) e negativos dificeis estritamente do split dev."""
    definicoes = carregar_definicoes(caminho_config)
    crs_trabalho = definicoes["projeto"]["crs_trabalho"]

    cov = gpd.read_file(caminho_coverage).to_crs(crs_trabalho)
    dev_cov = cov[(cov["split"] == "dev") & cov["status_cobertura"].isin(["baixado", "em_cache"])].copy()
    if dev_cov.empty:
        raise ValueError("Nenhum bloco do split dev encontrado em coverage.gpkg.")

    osm = gpd.read_file(caminho_osm).to_crs(crs_trabalho)
    verif = gpd.read_file(caminho_verificado).to_crs(crs_trabalho) if caminho_verificado.exists() else gpd.GeoDataFrame()
    osm_aprov_ids: set[str] = set()
    if not verif.empty and {"osm_id", "veredicto_clip"}.issubset(verif.columns):
        osm_aprov_ids = set(
            verif[(verif["veredicto_clip"] == "aprovado_visual") & (verif["osm_id"].astype(str) != "")]["osm_id"].astype(str)
        )

    rng = np.random.default_rng(semente)
    imagens: list[Image.Image] = []
    rotulos: list[int] = []
    grupos: list[str] = []
    tiles_usados: list[str] = sorted(dev_cov["tile_id"].astype(str).tolist())

    for _, bloco in dev_cov.iterrows():
        tid = str(bloco["tile_id"])
        arq = Path(str(bloco["arquivo_tile"]))
        if not arq.is_file():
            continue
        jbox = (float(bloco["janela_minx"]), float(bloco["janela_miny"]), float(bloco["janela_maxx"]), float(bloco["janela_maxy"]))
        img = Image.open(arq).convert("RGB")

        # 1) Positivos: quadras OSM no bloco dev nao cobertas (priorizando aprovadas pelo CLIP)
        sub_osm = osm[osm.geometry.centroid.within(bloco["geometry"]) & (osm["status_cobertura"] != "coberta_excluida")]
        for _, row_osm in sub_osm.iterrows():
            oid = str(row_osm.get("osm_id", ""))
            if osm_aprov_ids and oid not in osm_aprov_ids:
                continue
            oc = row_osm["geometry"].centroid
            # 4 rotacoes x 2 deslocamentos leves = 8 variacoes por quadra real
            for dx, dy in ((0.0, 0.0), (4.0, -4.0)):
                crop = _recortar_patch(img, jbox, oc.x + dx, oc.y + dy, lado_m=56.0)
                for k_rot in range(4):
                    imagens.append(crop.rotate(90 * k_rot))
                    rotulos.append(1)
                    grupos.append(tid)

        # 2) Negativos dificeis: falsos positivos rejeitados pelo CLIP em dev
        if not verif.empty and {"origem", "veredicto_clip"}.issubset(verif.columns):
            sub_neg = verif[
                verif.geometry.centroid.within(bloco["geometry"])
                & (verif["veredicto_clip"] == "rejeitado_visual")
            ]
            for _, row_neg in sub_neg.head(15).iterrows():
                nc = row_neg["geometry"].centroid
                imagens.append(_recortar_patch(img, jbox, nc.x, nc.y, lado_m=56.0))
                rotulos.append(0)
                grupos.append(tid)

        # 3) Negativos de fundo urbano em blocos sem OSM (distantes de qualquer OSM)
        if not bool(bloco["tem_osm"]):
            n_minx, n_miny = float(bloco["nucleo_minx"]), float(bloco["nucleo_miny"])
            n_maxx, n_maxy = float(bloco["nucleo_maxx"]), float(bloco["nucleo_maxy"])
            for _ in range(16):
                rx = float(rng.uniform(n_minx + 30.0, n_maxx - 30.0))
                ry = float(rng.uniform(n_miny + 30.0, n_maxy - 30.0))
                imagens.append(_recortar_patch(img, jbox, rx, ry, lado_m=56.0))
                rotulos.append(0)
                grupos.append(tid)

    return imagens, np.asarray(rotulos, dtype=np.int64), np.asarray(grupos), tiles_usados


def executar_treino_probe(
    destino_checkpoint: Path = PASTA_CV / "checkpoints/tennis_probe_v5.pt",
    destino_meta: Path = PASTA_CV / "checkpoints/tennis_probe_v5_meta.json",
    nome_modelo: str = MODELO_CLIP_PADRAO,
    semente: int = 42,
) -> dict[str, Any]:
    """Executa pipeline completo de treino do probe v5 no split dev e salva checkpoint."""
    imagens, rotulos, grupos, tiles_dev = construir_dataset_dev(semente=semente)
    model, proc = carregar_clip_local_ou_hub(nome_modelo=nome_modelo)
    embeddings, _ = extrair_embeddings_e_prompts(imagens, model, proc)

    modelo_probe, metricas_cv = treinar_modelo_probe(
        embeddings=embeddings,
        rotulos=rotulos,
        grupos=grupos,
        semente=semente,
    )

    destino_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": modelo_probe.state_dict(),
            "dim_entrada": int(embeddings.shape[1]),
            "dim_oculta": 128,
            "modelo_backbone": nome_modelo,
            "lado_recorte_m": 56.0,
            "tiles_dev": tiles_dev,
            "semente": semente,
        },
        destino_checkpoint,
    )

    resumo = {
        "data_treino_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backbone": nome_modelo,
        "split_treino": "dev (sem vazamento com auditoria)",
        "n_blocos_dev": len(tiles_dev),
        "n_amostras_total": int(len(rotulos)),
        "n_positivos": int((rotulos == 1).sum()),
        "n_negativos": int((rotulos == 0).sum()),
        "validacao_cruzada_dev": metricas_cv,
        "checkpoint": str(destino_checkpoint),
    }
    destino_meta.write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return resumo


def main(argv: list[str] | None = None) -> int:
    """CLI para treinar o checkpoint neural v5 estritamente no split dev."""
    parser = argparse.ArgumentParser(description="Treina probe neural v5 estritamente no split dev.")
    parser.add_argument("--semente", type=int, default=42, help="Semente deterministica.")
    args = parser.parse_args(argv)

    logger, _ = configurar_logger(nome="sp_tennis_courts.train_probe")
    logger.info("Treinando ProbeQuadraTenis v5 exclusivamente sobre o split dev...")
    resumo = executar_treino_probe(semente=args.semente)
    logger.info(
        "Treino concluido: amostras=%d (pos=%d, neg=%d), CV_dev=%s, checkpoint=%s",
        resumo["n_amostras_total"],
        resumo["n_positivos"],
        resumo["n_negativos"],
        resumo["validacao_cruzada_dev"],
        resumo["checkpoint"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
