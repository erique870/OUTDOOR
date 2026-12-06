# Quadras de Tênis Descobertas em São Paulo — CloudWalk × IMPA Tech

Projeto desenvolvido por Erique Silva para o desafio técnico **How Many Outdoor Tennis Courts in São Paulo?** da vaga *Computer Vision Internship with Satellite Imagery* (CloudWalk × IMPA Tech).

> Enunciado oficial: [computer-vision/sao-paulo-tennis-courts.md](computer-vision/sao-paulo-tennis-courts.md)

## Overview

O objetivo do projeto é determinar, de forma reproduzível e auditável, a quantidade de quadras de tênis ao ar livre (sem cobertura) no município de São Paulo, separando quadras confirmadas, casos incertos e omissões medidas por auditoria em blocos independentes.

As definições operacionais (território, regra de divisa por centroide, unidade de contagem, classes válidas, exclusões explícitas e CRS métrico `EPSG:31983`) estão centralizadas em [`computer-vision/configs/definitions.yaml`](computer-vision/configs/definitions.yaml).

## Architecture

```text
├── computer-vision/
│   ├── sao-paulo-tennis-courts.md  # Enunciado oficial do desafio
│   ├── configs/
│   │   └── definitions.yaml        # Definições operacionais, CRS e parâmetros da grade
│   ├── data/
│   │   ├── manifest.json           # Origem, datas e hashes SHA-256 dos insumos
│   │   ├── raw/                    # Malha oficial, extratos OSM e imagens brutas
│   │   ├── interim/                # Grade municipal e candidatos intermediários
│   │   └── processed/              # Recortes validados e splits de auditoria
│   ├── src/sp_tennis_courts/
│   │   ├── config.py               # Carregamento e validação de configurações e CRS
│   │   ├── logging_utils.py        # Logging estruturado (console + logs/*.log)
│   │   ├── boundary.py             # Malha municipal oficial (IBGE) e manifesto
│   │   ├── osm_baseline.py         # Linha de base cadastral no OpenStreetMap
│   │   ├── imagery.py              # Cliente WMS do GeoSampa e piloto de imagens
│   │   ├── grid.py                 # Grade municipal (núcleo 500 m + sobreposição 50 m)
│   │   ├── splits.py               # Splits estratificados (dev vs. auditoria)
│   │   ├── batch_fetch.py          # Download em lotes com retomada e cobertura
│   │   ├── detector.py             # Detector geométrico-visual e georreferenciamento
│   │   ├── reconcile.py            # Conciliação OSM + visual e deduplicação
│   │   ├── audit.py                # Auditoria 1-a-1, métricas e evidências visuais
│   │   └── cli.py                  # Ponto de entrada único do pipeline (--dry-run / --demo)
│   ├── outputs/                    # Inventário final, resumos e métricas
│   ├── logs/                       # Rastros de execução com timestamp UTC
│   ├── checkpoints/                # Pesos/checkpoints de modelos quando aplicável
│   ├── report/                     # Figuras, evidências visuais e relatório técnico
│   └── tests/                      # Testes automatizados (configuração, invariantes e CLI)
├── pyproject.toml                  # Dependências e configuração do pacote
└── uv.lock                         # Versões travadas para reprodutibilidade
```

## How to Run

### Pré-requisitos
- Python `3.12`
- [`uv`](https://docs.astral.sh/uv/)

### Instalação
```bash
uv sync --frozen
```

### Execução dos testes
```bash
uv run --frozen pytest -v
```

### Etapas de aquisição, grade e splits
```bash
uv run --frozen python -m sp_tennis_courts.boundary
uv run --frozen python -m sp_tennis_courts.osm_baseline
uv run --frozen python -m sp_tennis_courts.imagery --piloto
uv run --frozen python -m sp_tennis_courts.grid
uv run --frozen python -m sp_tennis_courts.splits
```

## Demo Guide

Para executar a demonstração completa ponta a ponta (grade, splits, lote em cache, detecção, conciliação, evidências visuais e auditoria):

```bash
uv run --frozen python -m sp_tennis_courts.cli --demo
```

Para apenas validar ambiente, definições congeladas e estrutura sem rodar o pipeline:

```bash
uv run --frozen python -m sp_tennis_courts.cli --dry-run
```

Ambas as execuções gravam logs estruturados em `computer-vision/logs/execucao_<timestamp>.log`. O relatório técnico consolidado está em [`computer-vision/report/relatorio_tecnico.md`](computer-vision/report/relatorio_tecnico.md).
