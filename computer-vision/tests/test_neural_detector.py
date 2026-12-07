"""Testes unitarios offline para treino do probe neural e detector v5."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import torch
from PIL import Image, ImageDraw
from shapely.geometry import box

from sp_tennis_courts.benchmark import executar_benchmark_ablacao
from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO
from sp_tennis_courts.detector import detectar_candidatos_em_imagem
from sp_tennis_courts.neural_detector import (
    detectar_candidatos_v5_em_imagem,
    rodar_detector_v5_em_lote,
)
from sp_tennis_courts.train_probe import ProbeQuadraTenis, treinar_modelo_probe


def test_treinar_modelo_probe_com_cv_e_checkpoint(tmp_path: Path) -> None:
    """Valida treino de ProbeQuadraTenis com CV por tile e persistencia em disco."""
    rng = np.random.default_rng(42)
    pos = rng.normal(loc=0.6, scale=0.25, size=(40, 32)).astype(np.float32)
    neg = rng.normal(loc=-0.6, scale=0.25, size=(60, 32)).astype(np.float32)
    embeds = np.vstack([pos, neg])
    embeds /= np.linalg.norm(embeds, axis=1, keepdims=True)
    rotulos = np.array([1] * 40 + [0] * 60, dtype=np.int64)
    grupos = np.array([f"T_{i % 5}" for i in range(100)])

    modelo, cv = treinar_modelo_probe(embeds, rotulos, grupos=grupos, epocas=40, semente=42)
    assert cv["n_folds_tile"] == 5
    assert cv["f1_oof"] >= 0.90

    ckpt_path = tmp_path / "probe.pt"
    torch.save(modelo.state_dict(), ckpt_path)
    recarregado = ProbeQuadraTenis(dim_entrada=32, dim_oculta=128)
    recarregado.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    recarregado.eval()
    with torch.no_grad():
        logits = recarregado(torch.from_numpy(embeds[:4]))
    assert logits.shape == (4,)


def test_detectar_v5_recupera_quadra_cinza_perdida_por_rgb(tmp_path: Path) -> None:
    """Prova que v5 detecta quadra de cimento cinza (que v3 por RGB perde)."""
    # Fundo de asfalto/terra escuro e quadra cinza neutro (R=G=B=135) de 36m x 18m a 0.5m/px
    img = Image.new("RGB", (1200, 1200), (60, 65, 60))
    desenho = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 564, 564, 636, 600
    desenho.rectangle([x0, y0, x1, y1], fill=(135, 135, 135))
    desenho.rectangle([x0 + 8, y0 + 6, x1 - 8, y1 - 6], outline=(245, 245, 245), width=2)
    desenho.line([x0 + 36, y0 + 6, x0 + 36, y1 - 6], fill=(245, 245, 245), width=2)

    caminho_img = tmp_path / "cimento_cinza.png"
    img.save(caminho_img, format="PNG")

    jbox = (324950.0, 7389950.0, 325550.0, 7390550.0)
    nbox = (325000.0, 7390000.0, 325500.0, 7390500.0)

    # Confirmacao: v3 heuristica por cor RGB nao encontra quadra cinza neutra
    det_v3 = detectar_candidatos_em_imagem(caminho_img, jbox, nbox, "SP_001_001")
    assert len(det_v3) == 0

    def mock_pontuar(janelas: list[Image.Image]) -> list[tuple[float, float, float]]:
        return [(0.92, 0.95, 0.87) for _ in janelas]

    det_v5 = detectar_candidatos_v5_em_imagem(
        caminho_imagem=caminho_img,
        janela_bbox=jbox,
        nucleo_bbox=nbox,
        tile_id="SP_001_001",
        fn_pontuar_janelas=mock_pontuar,
    )
    assert len(det_v5) >= 1
    assert det_v5[0]["confianca"] >= 0.70


def test_rodar_v5_em_lote_e_benchmark_incluir_v5(tmp_path: Path) -> None:
    """Valida execucao em lote da v5 e integracao com benchmark.py."""
    img = Image.new("RGB", (1200, 1200), (60, 65, 60))
    desenho = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 564, 564, 636, 600
    desenho.rectangle([x0, y0, x1, y1], fill=(135, 135, 135))
    desenho.rectangle([x0 + 8, y0 + 6, x1 - 8, y1 - 6], outline=(245, 245, 245), width=2)
    desenho.line([x0 + 36, y0 + 6, x0 + 36, y1 - 6], fill=(245, 245, 245), width=2)

    caminho_tile = tmp_path / "SP_001_001.png"
    img.save(caminho_tile, format="PNG")

    caminho_cov = tmp_path / "coverage.gpkg"
    gpd.GeoDataFrame(
        [
            {
                "tile_id": "SP_001_001",
                "status_cobertura": "em_cache",
                "arquivo_tile": str(caminho_tile),
                "janela_minx": 324950.0,
                "janela_miny": 7389950.0,
                "janela_maxx": 325550.0,
                "janela_maxy": 7390550.0,
                "nucleo_minx": 325000.0,
                "nucleo_miny": 7390000.0,
                "nucleo_maxx": 325500.0,
                "nucleo_maxy": 7390500.0,
                "geometry": box(325000.0, 7390000.0, 325500.0, 7390500.0),
            }
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_file(caminho_cov, driver="GPKG")

    caminho_osm = tmp_path / "osm.geojson"
    gpd.GeoDataFrame(
        [{"osm_id": "way/1", "status_cobertura": "cobertura_desconhecida", "geometry": box(325232.0, 7390250.0, 325268.0, 7390268.0)}],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_crs("EPSG:4326").to_file(caminho_osm, driver="GeoJSON")

    def mock_pontuar(janelas: list[Image.Image]) -> list[tuple[float, float, float]]:
        return [(0.92, 0.95, 0.87) for _ in janelas]

    resumo_v5 = rodar_detector_v5_em_lote(
        caminho_coverage=caminho_cov,
        destino_gpkg=tmp_path / "det_v5.gpkg",
        destino_resumo=tmp_path / "det_v5.json",
        fn_pontuar_janelas=mock_pontuar,
    )
    assert resumo_v5["versao_detector"] == "v5_neural_probe_clip"
    assert resumo_v5["total_deteccoes_brutas"] >= 1

    ab_path = tmp_path / "ablation.json"
    det_sum_path = tmp_path / "detector_summary.json"
    det_sum_path.write_text(json.dumps({"versao_detector": "v5_neural_probe_clip"}), encoding="utf-8")
    verif_gpkg = tmp_path / "verif_clip.gpkg"
    gpd.GeoDataFrame(
        [
            {"origem": "apenas_visual", "veredicto_clip": "aprovado_visual", "geometry": box(325232.0, 7390250.0, 325268.0, 7390268.0)},
        ],
        geometry="geometry",
        crs="EPSG:31983",
    ).to_file(verif_gpkg, driver="GPKG")

    executar_benchmark_ablacao(
        caminho_coverage=caminho_cov,
        caminho_osm=caminho_osm,
        caminho_verificado_clip=verif_gpkg,
        caminho_verifier_summary=tmp_path / "nao_existe.json",
        caminho_detector_summary=det_sum_path,
        destino_ablation=ab_path,
        caminho_config=CAMINHO_CONFIG_PADRAO,
        incluir_v5=True,
        fn_pontuar_v5=mock_pontuar,
    )
    dados = json.loads(ab_path.read_text(encoding="utf-8"))
    assert dados["variantes"]["v3_rotacionado_subdividido"]["casamentos_osm"] == 0
    assert dados["variantes"]["v5_neural_probe"]["casamentos_osm"] == 1
    assert "v5_neural_probe_clip_aprovado" in dados["variantes"]
    assert "v4_rotacionado_subdividido_clip_aprovado" not in dados["variantes"]
