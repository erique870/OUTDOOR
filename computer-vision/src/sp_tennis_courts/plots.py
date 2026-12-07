"""Geracao reproduzivel de mapas e graficos tecnicos a partir dos JSONs e GeoPackages oficiais."""

import argparse
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
from PIL import Image, ImageDraw, ImageFont

from sp_tennis_courts.config import CAMINHO_CONFIG_PADRAO, PASTA_CV, carregar_definicoes
from sp_tennis_courts.logging_utils import configurar_logger

COR_FUNDO = (250, 250, 252)
COR_TEXTO = (24, 28, 36)
COR_SUBTEXTO = (90, 98, 112)
COR_BORDA = (210, 215, 224)


def _carregar_fonte(tamanho: int, negrito: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Carrega fonte TrueType escalavel com fallback seguro para Pillow."""
    candidatos = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
        if negrito
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for caminho in candidatos:
        if Path(caminho).is_file():
            try:
                return ImageFont.truetype(caminho, size=tamanho)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=tamanho)
    except TypeError:
        return ImageFont.load_default()


def _desenhar_poligono_geo(
    desenho: ImageDraw.ImageDraw,
    geom: Any,
    transform: Any,
    fill: tuple[int, int, int] | None = None,
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    """Desenha Polygon ou MultiPolygon projetado em coordenadas de imagem."""
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == "MultiPolygon":
        for parte in geom.geoms:
            _desenhar_poligono_geo(desenho, parte, transform, fill=fill, outline=outline, width=width)
        return
    if geom.geom_type == "Polygon":
        pts = [transform(x, y) for x, y in geom.exterior.coords]
        if len(pts) >= 3:
            desenho.polygon(pts, fill=fill, outline=outline, width=width)


def gerar_mapa_cobertura(
    caminho_malha: Path = PASTA_CV / "data/raw/sp_municipio_31983.gpkg",
    caminho_grade: Path = PASTA_CV / "data/interim/sp_grid.gpkg",
    caminho_coverage: Path = PASTA_CV / "outputs/coverage.gpkg",
    caminho_osm: Path = PASTA_CV / "data/interim/osm_tennis_sp.geojson",
    caminho_cov_summary: Path = PASTA_CV / "outputs/coverage_summary.json",
    destino_png: Path = PASTA_CV / "report/figuras/mapa_cobertura_sp.png",
    caminho_config: Path = CAMINHO_CONFIG_PADRAO,
) -> Path:
    """Gera mapa municipal de Sao Paulo com grade, splits, blocos processados e pontos OSM."""
    definicoes = carregar_definicoes(caminho_config)
    crs_trabalho = definicoes["projeto"]["crs_trabalho"]

    malha = gpd.read_file(caminho_malha).to_crs(crs_trabalho)
    grade = gpd.read_file(caminho_grade).to_crs(crs_trabalho) if caminho_grade.exists() else gpd.GeoDataFrame()
    cov = gpd.read_file(caminho_coverage).to_crs(crs_trabalho) if caminho_coverage.exists() else gpd.GeoDataFrame()
    osm = gpd.read_file(caminho_osm).to_crs(crs_trabalho) if caminho_osm.exists() else gpd.GeoDataFrame()
    cov_sum = json.loads(caminho_cov_summary.read_text(encoding="utf-8")) if caminho_cov_summary.exists() else {}

    largura, altura = 1400, 1550
    margem_x, margem_topo, margem_base = 80, 140, 160
    minx, miny, maxx, maxy = malha.total_bounds
    span_x = max(1.0, float(maxx - minx))
    span_y = max(1.0, float(maxy - miny))

    area_w = largura - 2 * margem_x
    area_h = altura - margem_topo - margem_base
    escala = min(area_w / span_x, area_h / span_y)
    off_x = margem_x + (area_w - span_x * escala) / 2.0
    off_y = margem_topo + (area_h - span_y * escala) / 2.0

    def _tx(x: float, y: float) -> tuple[float, float]:
        return (off_x + (float(x) - minx) * escala, off_y + (maxy - float(y)) * escala)

    img = Image.new("RGB", (largura, altura), COR_FUNDO)
    desenho = ImageDraw.Draw(img)

    # 1) Malha municipal de Sao Paulo
    for geom in malha.geometry:
        _desenhar_poligono_geo(desenho, geom, _tx, fill=(234, 238, 244), outline=(70, 82, 98), width=2)

    # 2) Grade municipal de fundo (contorno sutil)
    if not grade.empty:
        for geom in grade.geometry:
            _desenhar_poligono_geo(desenho, geom, _tx, fill=None, outline=(215, 220, 228), width=1)

    # 3) Blocos processados coloridos por papel/split
    cores_split = {
        "expansao_com_osm": ((16, 185, 129), (6, 120, 82)),
        "dev": ((37, 99, 235), (29, 78, 216)),
        "auditoria": ((147, 51, 234), (107, 33, 168)),
    }
    if not cov.empty:
        validos = cov[cov["status_cobertura"].isin(["baixado", "em_cache"])].copy()
        for _, row in validos.iterrows():
            sp = str(row.get("split", "expansao_com_osm"))
            fill_c, out_c = cores_split.get(sp, ((16, 185, 129), (6, 120, 82)))
            _desenhar_poligono_geo(desenho, row["geometry"], _tx, fill=fill_c, outline=out_c, width=1)

    # 4) Pontos OSM sobrepostos
    if not osm.empty:
        for geom in osm.geometry:
            cx, cy = _tx(geom.centroid.x, geom.centroid.y)
            desenho.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(245, 158, 11), outline=(146, 64, 14), width=1)

    # Cabecalho e metricas de cobertura
    f_titulo = _carregar_fonte(34, negrito=True)
    f_sub = _carregar_fonte(20)
    f_leg = _carregar_fonte(18)
    f_leg_b = _carregar_fonte(18, negrito=True)

    desenho.text((70, 38), "Cobertura Municipal e Amostragem Estratificada — Sao Paulo", font=f_titulo, fill=COR_TEXTO)
    blocos_val = cov_sum.get("blocos_validos", len(cov))
    area_km2 = cov_sum.get("area_processada_km2", 0.0)
    frac_pct = 100.0 * float(cov_sum.get("fracao_municipio_sp", 0.0))
    subtitulo = (
        f"Malha IBGE 3550308 (EPSG:31983) | Grade: {len(grade)} blocos | "
        f"Processados: {blocos_val} blocos ({area_km2:.2f} km2, {frac_pct:.2f}% do municipio)"
    )
    desenho.text((70, 84), subtitulo, font=f_sub, fill=COR_SUBTEXTO)

    # Barra de escala de 10 km no rodape esquerdo
    px_10km = 10_000.0 * escala
    sx0, sy0 = 80.0, float(altura - 85)
    desenho.rectangle([sx0, sy0, sx0 + px_10km, sy0 + 8], fill=COR_TEXTO)
    desenho.text((sx0, sy0 - 26), "0", font=f_leg, fill=COR_TEXTO)
    desenho.text((sx0 + px_10km - 22, sy0 - 26), "10 km", font=f_leg, fill=COR_TEXTO)

    # Seta Norte no topo direito
    nx, ny = largura - 105, 175
    desenho.polygon([(nx, ny - 28), (nx - 12, ny + 10), (nx, ny + 2), (nx + 12, ny + 10)], fill=COR_TEXTO)
    desenho.text((nx - 8, ny + 14), "N", font=f_leg_b, fill=COR_TEXTO)

    # Caixa de legenda no canto inferior direito
    lx0, ly0, lx1, ly1 = largura - 520, altura - 255, largura - 60, altura - 45
    desenho.rectangle([lx0, ly0, lx1, ly1], fill=(255, 255, 255), outline=COR_BORDA, width=2)
    desenho.text((lx0 + 20, ly0 + 16), "Legenda", font=f_leg_b, fill=COR_TEXTO)

    itens_leg = [
        ("quadrado", (234, 238, 244), (70, 82, 98), "Municipio de Sao Paulo / Grade 500 m"),
        ("quadrado", (16, 185, 129), (6, 120, 82), "Expansao com_osm (100% blocos com OSM)"),
        ("quadrado", (37, 99, 235), (29, 78, 216), "Split dev (15 com_osm + 15 sem_osm)"),
        ("quadrado", (147, 51, 234), (107, 33, 168), "Split auditoria cega (15 + 15 blocos)"),
        ("circulo", (245, 158, 11), (146, 64, 14), f"Cadastro OSM ({len(osm)} feicoes em SP)"),
    ]
    for idx, (forma, fill_c, out_c, texto) in enumerate(itens_leg):
        iy = ly0 + 52 + idx * 30
        if forma == "quadrado":
            desenho.rectangle([lx0 + 20, iy + 2, lx0 + 40, iy + 22], fill=fill_c, outline=out_c, width=2)
        else:
            desenho.ellipse([lx0 + 23, iy + 5, lx0 + 37, iy + 19], fill=fill_c, outline=out_c, width=1)
        desenho.text((lx0 + 52, iy), texto, font=f_leg, fill=COR_TEXTO)

    destino_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(destino_png, format="PNG")
    return destino_png


def gerar_grafico_ablacao(
    caminho_ablation: Path = PASTA_CV / "outputs/ablation_summary.json",
    destino_png: Path = PASTA_CV / "report/figuras/ablacao_detector.png",
) -> Path:
    """Gera grafico comparativo das variantes v1..v4 (casamentos OSM vs propostas filtradas)."""
    dados = json.loads(caminho_ablation.read_text(encoding="utf-8"))
    variantes = dados.get("variantes", {})

    ordem = [
        ("v1_alinhado_eixos", "v1\nEixos", (148, 163, 184)),
        ("v2_rotacionado", "v2\nRotac.", (59, 130, 246)),
        ("v3_rotacionado_subdividido", "v3\n+Clubes", (16, 185, 129)),
        ("v4_rotacionado_subdividido_clip_aprovado", "v4\n+CLIP Apr.", (245, 158, 11)),
        ("v4_rotacionado_subdividido_clip_aprovado_ou_incerto", "v4\n+CLIP A/I", (234, 88, 12)),
        ("v5_neural_probe", "v5\nNeural", (139, 92, 246)),
        ("v5_neural_probe_clip_aprovado", "v5\n+CLIP Apr.", (16, 185, 129)),
        ("v5_neural_probe_clip_aprovado_ou_incerto", "v5\n+CLIP A/I", (234, 88, 12)),
    ]
    itens = [(k, lbl, cor, variantes[k]) for k, lbl, cor in ordem if k in variantes]

    largura, altura = 1520, 860
    img = Image.new("RGB", (largura, altura), COR_FUNDO)
    desenho = ImageDraw.Draw(img)

    f_tit = _carregar_fonte(32, negrito=True)
    f_sub = _carregar_fonte(19)
    f_sec = _carregar_fonte(22, negrito=True)
    f_lbl = _carregar_fonte(15 if len(itens) >= 6 else 17)
    f_val = _carregar_fonte(17 if len(itens) >= 6 else 18, negrito=True)

    blocos_av = dados.get("blocos_avaliados", 0)
    total_osm = itens[0][3].get("total_osm_recorte", 0) if itens else 0
    desenho.text((60, 34), "Ablacao do Detector (Heuristico vs Neural v5) e Verificador CLIP", font=f_tit, fill=COR_TEXTO)
    desenho.text(
        (60, 78),
        f"Avaliado em {blocos_av} blocos contra {total_osm} candidatos OSM nao cobertos no recorte",
        font=f_sub,
        fill=COR_SUBTEXTO,
    )

    def _desenhar_painel(
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        titulo_painel: str,
        valores: list[int],
        rotulos_extra: list[str],
    ) -> None:
        desenho.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=COR_BORDA, width=2)
        desenho.text((x0 + 24, y0 + 18), titulo_painel, font=f_sec, fill=COR_TEXTO)

        plot_x0, plot_y0 = x0 + 60, y0 + 80
        plot_x1, plot_y1 = x1 - 30, y1 - 110
        desenho.line([(plot_x0, plot_y1), (plot_x1, plot_y1)], fill=COR_TEXTO, width=2)
        desenho.line([(plot_x0, plot_y0), (plot_x0, plot_y1)], fill=COR_TEXTO, width=2)

        vmax = max(valores) if valores and max(valores) > 0 else 1
        n = max(1, len(itens))
        passo = (plot_x1 - plot_x0) / float(n)
        larg_barra = min(82.0, passo * 0.56)

        for idx, ((_, lbl, cor, _), val, extra) in enumerate(zip(itens, valores, rotulos_extra)):
            cx = plot_x0 + (idx + 0.5) * passo
            bx0 = cx - larg_barra / 2.0
            bx1 = cx + larg_barra / 2.0
            h_bar = (float(val) / float(vmax)) * (plot_y1 - plot_y0 - 30)
            by0 = plot_y1 - h_bar
            desenho.rectangle([bx0, by0, bx1, plot_y1], fill=cor, outline=COR_TEXTO, width=1)

            txt_v = f"{val}"
            desenho.text((bx0 + 6, max(plot_y0, by0 - 28)), txt_v, font=f_val, fill=COR_TEXTO)
            if extra:
                desenho.text((bx0, max(plot_y0 - 20, by0 - 50)), extra, font=f_lbl, fill=COR_SUBTEXTO)

            for linha_i, parte in enumerate(lbl.split("\n")):
                desenho.text((bx0, plot_y1 + 14 + linha_i * 22), parte, font=f_lbl, fill=COR_TEXTO)

    _desenhar_painel(
        60,
        130,
        740,
        800,
        "A. Casamentos com o Cadastro OSM (Recall)",
        [int(it[3]["casamentos_osm"]) for it in itens],
        [f"{100.0 * float(it[3].get('taxa_casamento_osm') or 0.0):.2f}%" for it in itens],
    )

    _desenhar_painel(
        780,
        130,
        1460,
        800,
        "B. Volume de Propostas e Filtragem CLIP",
        [int(it[3]["total_propostas"]) for it in itens],
        [f"{float(it[3].get('tempo_relogio_s', 0.0)):.0f}s" for it in itens],
    )

    destino_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(destino_png, format="PNG")
    return destino_png


def gerar_grafico_distribuicao_clip(
    caminho_verifier: Path = PASTA_CV / "outputs/verifier_summary.json",
    destino_png: Path = PASTA_CV / "report/figuras/distribuicao_clip.png",
) -> Path:
    """Gera grafico das classes preditas pelo CLIP e veredictos por origem (visual vs OSM)."""
    dados = json.loads(caminho_verifier.read_text(encoding="utf-8"))
    por_classe = dados.get("por_classe_predita_clip", {})
    visuais = dados.get("visuais_por_veredicto", {})
    apenas_osm = dados.get("apenas_osm_por_veredicto", {})

    largura, altura = 1520, 860
    img = Image.new("RGB", (largura, altura), COR_FUNDO)
    desenho = ImageDraw.Draw(img)

    f_tit = _carregar_fonte(32, negrito=True)
    f_sub = _carregar_fonte(19)
    f_sec = _carregar_fonte(22, negrito=True)
    f_lbl = _carregar_fonte(17)
    f_val = _carregar_fonte(18, negrito=True)

    desenho.text((60, 34), "Triagem Zero-Shot CLIP (openai/clip-vit-base-patch32 em CPU)", font=f_tit, fill=COR_TEXTO)
    desenho.text(
        (60, 78),
        f"Total avaliado: {dados.get('total_avaliados', 0)} recortes em {dados.get('duracao_inferencia_s', 0.0)} s",
        font=f_sub,
        fill=COR_SUBTEXTO,
    )

    # Painel A: barras horizontais das 5 classes preditas
    x0, y0, x1, y1 = 60, 130, 820, 800
    desenho.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=COR_BORDA, width=2)
    desenho.text((x0 + 24, y0 + 18), "A. Classes Preditivas CLIP (Todos os Candidatos)", font=f_sec, fill=COR_TEXTO)

    nomes_classes = [
        ("telhado_ou_edificio", "Telhado / Edificio", (239, 68, 68)),
        ("quadra_tenis_descoberta", "Quadra Tenis Desc.", (16, 185, 129)),
        ("vegetacao_ou_rua", "Vegetacao / Rua", (107, 114, 128)),
        ("quadra_coberta", "Quadra Coberta", (168, 85, 247)),
        ("outro_esporte", "Outro Esporte", (245, 158, 11)),
    ]
    max_cls = max([int(por_classe.get(k, 0)) for k, _, _ in nomes_classes] + [1])
    bar_x0, bar_x1 = x0 + 230, x1 - 95
    for idx, (chave, rot, cor) in enumerate(nomes_classes):
        val = int(por_classe.get(chave, 0))
        cy = y0 + 115 + idx * 105
        w_bar = (float(val) / float(max_cls)) * (bar_x1 - bar_x0)
        desenho.text((x0 + 24, cy + 12), rot, font=f_lbl, fill=COR_TEXTO)
        desenho.rectangle([bar_x0, cy, bar_x0 + w_bar, cy + 48], fill=cor, outline=COR_TEXTO, width=1)
        desenho.text((bar_x0 + w_bar + 10, cy + 12), str(val), font=f_val, fill=COR_TEXTO)

    # Painel B: Veredicto CLIP por Origem (Visual vs Apenas OSM)
    bx0, by0, bx1, by1 = 860, 130, 1460, 800
    desenho.rectangle([bx0, by0, bx1, by1], fill=(255, 255, 255), outline=COR_BORDA, width=2)
    desenho.text((bx0 + 24, by0 + 18), "B. Veredicto CLIP por Origem", font=f_sec, fill=COR_TEXTO)

    grupos = [
        ("Propostas Visuais", visuais),
        ("Apenas OSM", apenas_osm),
    ]
    veredictos = [
        ("aprovado_visual", "Aprovado", (16, 185, 129)),
        ("incerto_visual", "Incerto", (245, 158, 11)),
        ("rejeitado_visual", "Rejeitado", (239, 68, 68)),
    ]
    px0, py0, px1, py1 = bx0 + 55, by0 + 120, bx1 - 40, by1 - 120
    desenho.line([(px0, py1), (px1, py1)], fill=COR_TEXTO, width=2)

    totais_g = [max(1, sum(int(g_dict.get(k, 0)) for k, _, _ in veredictos)) for _, g_dict in grupos]
    for g_idx, ((g_nome, g_dict), tot_g) in enumerate(zip(grupos, totais_g)):
        cx = px0 + (g_idx + 0.5) * ((px1 - px0) / 2.0)
        bw = 130.0
        y_base = float(py1)
        alt_total = float(py1 - py0)
        for v_key, _, cor in veredictos:
            qtd = int(g_dict.get(v_key, 0))
            frac = float(qtd) / float(tot_g)
            h_seg = frac * alt_total
            if h_seg > 0:
                desenho.rectangle([cx - bw / 2.0, y_base - h_seg, cx + bw / 2.0, y_base], fill=cor, outline=COR_TEXTO, width=1)
                if h_seg >= 24:
                    desenho.text(
                        (cx - bw / 2.0 + 12, y_base - h_seg / 2.0 - 10),
                        f"{qtd} ({100.0 * frac:.0f}%)",
                        font=f_lbl,
                        fill=(255, 255, 255),
                    )
            y_base -= h_seg
        desenho.text((cx - bw / 2.0, py1 + 14), f"{g_nome}\n(n={tot_g})", font=f_lbl, fill=COR_TEXTO)

    # Legenda no topo do Painel B
    for idx, (_, rot_v, cor) in enumerate(veredictos):
        lx = bx0 + 30 + idx * 185
        ly = by0 + 70
        desenho.rectangle([lx, ly, lx + 20, ly + 20], fill=cor, outline=COR_TEXTO, width=1)
        desenho.text((lx + 28, ly), rot_v, font=f_lbl, fill=COR_TEXTO)

    destino_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(destino_png, format="PNG")
    return destino_png


def gerar_todas_figuras(diretorio_figuras: Path = PASTA_CV / "report/figuras") -> list[Path]:
    """Gera o conjunto completo de mapas e graficos tecnicos."""
    return [
        gerar_mapa_cobertura(destino_png=diretorio_figuras / "mapa_cobertura_sp.png"),
        gerar_grafico_ablacao(destino_png=diretorio_figuras / "ablacao_detector.png"),
        gerar_grafico_distribuicao_clip(destino_png=diretorio_figuras / "distribuicao_clip.png"),
    ]


def main() -> int:
    """Ponto de entrada CLI para geracao reproduzivel de figuras."""
    logger, _ = configurar_logger(nome="sp_tennis_courts.plots")
    logger.info("Gerando mapa de cobertura e graficos tecnicos...")
    caminhos = gerar_todas_figuras()
    for p in caminhos:
        logger.info("Figura gerada: %s", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
