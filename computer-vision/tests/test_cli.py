"""Testes de fumaca para a interface de linha de comando (CLI) e logging."""

import json
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Point, box

from sp_tennis_courts.cli import construir_parser, executar_demo, executar_dry_run, main
from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV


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
    """Garante que o parser reconhece as flags --demo e --sem-clip."""
    args = construir_parser().parse_args(["--demo", "--sem-clip"])
    assert args.demo is True
    assert args.sem_clip is True


def test_executar_demo_nao_sobrescreve_outputs_oficiais(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Garante que a demo roda offline com insumos locais e preserva os JSONs oficiais."""
    resumo_oficial = (PASTA_CV / "outputs/coverage_summary.json").resolve()
    antes = resumo_oficial.read_text(encoding="utf-8") if resumo_oficial.exists() else None

    # Monta workspace sintetico isolado em tmp_path para rodar sem rede ou cache externo
    cv_tmp = tmp_path / "computer-vision"
    for sub in ("configs", "data/raw/tiles", "data/interim", "data/processed", "outputs", "logs", "report"):
        (cv_tmp / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(CAMINHO_CONFIG_PADRAO, cv_tmp / "configs/definitions.yaml")

    poligono_sp = box(325000.0, 7390000.0, 325500.0, 7390500.0)
    gpd.GeoDataFrame({"codigo_ibge": ["3550308"]}, geometry=[poligono_sp], crs="EPSG:31983").to_file(
        cv_tmp / "data/raw/sp_municipio_31983.gpkg",
        driver="GPKG",
    )
    gpd.GeoDataFrame(
        {"osm_id": ["node/1"], "status_cobertura": ["cobertura_desconhecida"]},
        geometry=[Point(325250.0, 7390250.0)],
        crs="EPSG:31983",
    ).to_crs("EPSG:4326").to_file(cv_tmp / "data/interim/osm_tennis_sp.geojson", driver="GeoJSON")

    bloco = {
        "tile_id": "SP_000_000",
        "col": 0,
        "row": 0,
        "nucleo_minx": 325000.0,
        "nucleo_miny": 7390000.0,
        "nucleo_maxx": 325500.0,
        "nucleo_maxy": 7390500.0,
        "janela_minx": 324950.0,
        "janela_miny": 7389950.0,
        "janela_maxx": 325550.0,
        "janela_maxy": 7390550.0,
        "area_dentro_sp_m2": 250000.0,
        "tem_osm": True,
        "qtd_osm": 1,
        "split": "dev",
        "estrato": "com_osm",
        "geometry": poligono_sp,
    }
    gpd.GeoDataFrame([bloco], geometry="geometry", crs="EPSG:31983").to_file(
        cv_tmp / "data/interim/sp_grid.gpkg",
        driver="GPKG",
    )
    gpd.GeoDataFrame([bloco], geometry="geometry", crs="EPSG:31983").to_file(
        cv_tmp / "data/processed/splits.gpkg",
        driver="GPKG",
    )

    arr = np.random.default_rng(7).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    Image.fromarray(arr).save(cv_tmp / "data/raw/tiles/SP_000_000.png", format="PNG")

    def mock_pontuar(imagens: list[Image.Image]) -> list[dict[str, float]]:
        return [{"quadra_tenis_descoberta": 0.85, "telhado_ou_edificio": 0.15} for _ in imagens]

    def mock_pontuar_v5(janelas: list[Image.Image]) -> list[tuple[float, float, float]]:
        return [(0.90, 0.92, 0.86) for _ in janelas]

    monkeypatch.chdir(tmp_path)
    dir_demo = cv_tmp / "outputs/demo"
    dir_ev = cv_tmp / "report/evidencias_demo"
    caminho_log = executar_demo(
        caminho_config=cv_tmp / "configs/definitions.yaml",
        limite_blocos=1,
        diretorio_demo=dir_demo,
        diretorio_evidencias_demo=dir_ev,
        usar_clip=True,
        fn_pontuar_clip=mock_pontuar,
        usar_v5=True,
        fn_pontuar_v5=mock_pontuar_v5,
    )

    assert caminho_log.exists()
    assert (dir_demo / "coverage_summary.json").exists()
    assert (dir_demo / "detector_summary.json").exists()
    assert json.loads((dir_demo / "detector_summary.json").read_text(encoding="utf-8"))["versao_detector"] == "v5_neural_probe_clip"
    assert (dir_demo / "inventory_summary.json").exists()
    assert (dir_demo / "verifier_summary.json").exists()
    assert (dir_demo / "metrics.json").exists()

    if antes is not None:
        assert resumo_oficial.read_text(encoding="utf-8") == antes
