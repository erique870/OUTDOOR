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
│   │   └── cli.py                  # Ponto de entrada único do pipeline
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

## Demo Guide

Para validar o ambiente, as definições congeladas, a estrutura de diretórios e a geração de logs sem baixar dados externos:

```bash
uv run --frozen python -m sp_tennis_courts.cli --dry-run
```

A execução grava um arquivo de log detalhado em `logs/execucao_<timestamp>.log` e exibe o resumo das configurações carregadas no terminal.
