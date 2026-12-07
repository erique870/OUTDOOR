"""Testes unitarios para o detector geometrico-visual e conversao pixel -> mapa."""

from pathlib import Path

import math
from PIL import Image, ImageDraw

from sp_tennis_courts.detector import caixa_pixel_para_poligono, detectar_candidatos_em_imagem


def test_caixa_pixel_para_poligono() -> None:
    """Verifica a transformacao linear correta entre coordenadas de pixel e EPSG:31983."""
    poly = caixa_pixel_para_poligono(
        x1_px=100,
        y1_px=100,
        x2_px=200,
        y2_px=200,
        janela_bbox=(325000.0, 7390000.0, 325600.0, 7390600.0),
        largura_px=2400,
        altura_px=2400,
    )
    # 0.25 m/px -> 100 px = 25 m
    minx, miny, maxx, maxy = poly.bounds
    assert abs(minx - 325025.0) < 1e-6
    assert abs(maxx - 325050.0) < 1e-6
    assert abs(maxy - 7390575.0) < 1e-6
    assert abs(miny - 7390550.0) < 1e-6


def test_detectar_candidatos_em_imagem_sintetica(tmp_path: Path) -> None:
    """Detecta quadra na escala real dentro do nucleo e rejeita objetos fora de escala ou na margem."""
    # Janela 600 m x 600 m a 0.5 m/px (1200 x 1200 px)
    img = Image.new("RGB", (1200, 1200), (140, 140, 140))
    desenho = ImageDraw.Draw(img)

    # 1) Quadra valida dentro do nucleo: 36 m x 18 m -> 72 px x 36 px
    x0, y0, x1, y1 = 400, 400, 472, 436
    desenho.rectangle([x0, y0, x1, y1], fill=(185, 85, 50))
    # Linhas brancas internas de quadra de tenis
    desenho.rectangle([x0 + 8, y0 + 6, x1 - 8, y1 - 6], outline=(245, 245, 245), width=2)
    desenho.line([x0 + 36, y0 + 6, x0 + 36, y1 - 6], fill=(245, 245, 245), width=2)

    # 2) Objeto verde gigante fora de escala (80 m x 80 m -> 160 px x 160 px)
    desenho.rectangle([700, 700, 860, 860], fill=(40, 140, 60))

    # 3) Quadra valida na margem de sobreposicao (fora do nucleo: x=20..92 -> < 100 px)
    desenho.rectangle([20, 500, 92, 536], fill=(40, 140, 60))
    desenho.rectangle([28, 506, 84, 530], outline=(245, 245, 245), width=2)

    caminho_img = tmp_path / "sintetica.png"
    img.save(caminho_img, format="PNG")

    deteccoes = detectar_candidatos_em_imagem(
        caminho_imagem=caminho_img,
        janela_bbox=(324950.0, 7389950.0, 325550.0, 7390550.0),
        nucleo_bbox=(325000.0, 7390000.0, 325500.0, 7390500.0),
        tile_id="SP_001_001",
    )

    assert len(deteccoes) == 1
    det = deteccoes[0]
    assert det["tipo_piso"] == "saibro"
    assert 500.0 <= det["area_m2"] <= 800.0
    assert det["confianca"] > 0.5


def test_detectar_quadra_inclinada_45_graus(tmp_path: Path) -> None:
    """Garante que quadras rotacionadas a 45 graus sao detectadas com razao real."""
    img = Image.new("RGB", (1200, 1200), (140, 140, 140))
    desenho = ImageDraw.Draw(img)

    # Quadra de 36 m x 18 m (72 px x 36 px) girada a 45 graus no centro (600, 600)
    cx, cy = 600.0, 600.0
    angulo = math.radians(45.0)
    cos_a, sin_a = math.cos(angulo), math.sin(angulo)

    def _rot(dx: float, dy: float) -> tuple[float, float]:
        return (cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a)

    ext = [_rot(-36, -18), _rot(36, -18), _rot(36, 18), _rot(-36, 18)]
    desenho.polygon(ext, fill=(40, 140, 60))

    # Linhas brancas internas tambem rotacionadas
    linhas_int = [_rot(-28, -12), _rot(28, -12), _rot(28, 12), _rot(-28, 12)]
    desenho.polygon(linhas_int + [linhas_int[0]], outline=(245, 245, 245), width=2)
    rede_a, rede_b = _rot(0, -12), _rot(0, 12)
    desenho.line([rede_a, rede_b], fill=(245, 245, 245), width=2)

    caminho_img = tmp_path / "rotacionada.png"
    img.save(caminho_img, format="PNG")

    deteccoes = detectar_candidatos_em_imagem(
        caminho_imagem=caminho_img,
        janela_bbox=(324950.0, 7389950.0, 325550.0, 7390550.0),
        nucleo_bbox=(325000.0, 7390000.0, 325500.0, 7390500.0),
        tile_id="SP_001_001",
    )

    assert len(deteccoes) == 1
    det = deteccoes[0]
    assert det["tipo_piso"] == "quadra_rapida"
    assert 1.7 <= det["razao_aspecto"] <= 2.3
    assert 500.0 <= det["area_m2"] <= 800.0


def test_detectar_duas_quadras_contiguas_em_clube(tmp_path: Path) -> None:
    """Garante que duas quadras lado a lado com piso continuo sao subdivididas em 2 unidades."""
    # Janela 600 m x 600 m a 0.5 m/px (1200 x 1200 px)
    img = Image.new("RGB", (1200, 1200), (140, 140, 140))
    desenho = ImageDraw.Draw(img)

    # Bloco unico de 36 m x 36 m (72 px x 72 px) representando 2 quadras lado a lado (36 m x 18 m cada)
    x0, y0 = 400, 400
    desenho.rectangle([x0, y0, x0 + 72, y0 + 72], fill=(185, 85, 50))
    # Linhas brancas da quadra superior (y0..y0+36) e da quadra inferior (y0+36..y0+72)
    for dy in (0, 36):
        desenho.rectangle([x0 + 8, y0 + dy + 6, x0 + 64, y0 + dy + 30], outline=(245, 245, 245), width=2)
        desenho.line([x0 + 36, y0 + dy + 6, x0 + 36, y0 + dy + 30], fill=(245, 245, 245), width=2)

    caminho_img = tmp_path / "clube_contiguo.png"
    img.save(caminho_img, format="PNG")

    deteccoes = detectar_candidatos_em_imagem(
        caminho_imagem=caminho_img,
        janela_bbox=(324950.0, 7389950.0, 325550.0, 7390550.0),
        nucleo_bbox=(325000.0, 7390000.0, 325500.0, 7390500.0),
        tile_id="SP_001_001",
    )

    assert len(deteccoes) == 2
    centros_y = sorted(d["geometry"].centroid.y for d in deteccoes)
    assert abs((centros_y[1] - centros_y[0]) - 18.0) < 3.0


def test_detectar_quadra_saibro_sombreada(tmp_path: Path) -> None:
    """Garante deteccao de quadra de saibro sob sombra leve (RGB mais escuro)."""
    img = Image.new("RGB", (1200, 1200), (120, 120, 120))
    desenho = ImageDraw.Draw(img)

    x0, y0, x1, y1 = 400, 400, 472, 436
    desenho.rectangle([x0, y0, x1, y1], fill=(88, 72, 58))
    desenho.rectangle([x0 + 8, y0 + 6, x1 - 8, y1 - 6], outline=(220, 220, 220), width=2)
    desenho.line([x0 + 36, y0 + 6, x0 + 36, y1 - 6], fill=(220, 220, 220), width=2)

    caminho_img = tmp_path / "saibro_sombreado.png"
    img.save(caminho_img, format="PNG")

    deteccoes = detectar_candidatos_em_imagem(
        caminho_imagem=caminho_img,
        janela_bbox=(324950.0, 7389950.0, 325550.0, 7390550.0),
        nucleo_bbox=(325000.0, 7390000.0, 325500.0, 7390500.0),
        tile_id="SP_001_001",
    )

    assert len(deteccoes) == 1
    assert deteccoes[0]["tipo_piso"] == "saibro"
