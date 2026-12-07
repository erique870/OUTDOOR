# Quadras de Tênis Descobertas em São Paulo — CloudWalk × IMPA Tech

Projeto desenvolvido por Erique Silva para o desafio técnico **How Many Outdoor Tennis Courts in São Paulo?** da vaga *Computer Vision Internship with Satellite Imagery* (CloudWalk × IMPA Tech).

> Enunciado oficial: [computer-vision/sao-paulo-tennis-courts.md](computer-vision/sao-paulo-tennis-courts.md)

## Overview

O objetivo do projeto é determinar, de forma reproduzível e auditável, a quantidade de quadras de tênis ao ar livre (sem cobertura) no município de São Paulo, separando quadras confirmadas, casos incertos e omissões medidas por auditoria em blocos independentes.

As definições operacionais (território, regra de divisa por centroide, unidade de contagem, classes válidas, exclusões explícitas e CRS métrico `EPSG:31983`) estão centralizadas em [`computer-vision/configs/definitions.yaml`](computer-vision/configs/definitions.yaml).

## Architecture

```mermaid
flowchart LR
    IBGE["IBGE Malhas v3"] --> Grade["Grade 500m + 50m (grid.py)"]
    OSM["OSM Overpass"] --> Grade
    Grade --> Splits["Splits dev vs auditoria (splits.py)"]
    GeoSampa["GeoSampa WMS ORTO_RGB_2020"] --> Lote["Download em lotes (batch_fetch.py)"]
    Splits --> Lote
    Lote --> Detector["Detector neural v5 + local (neural_detector.py)"]
    Detector --> Conciliacao["Conciliacao + IDs estaveis (reconcile.py)"]
    OSM --> Conciliacao
    Conciliacao --> Verificador["Verificador zero-shot CLIP (verifier.py)"]
    Verificador --> Auditoria["Auditoria 1-a-1 + Evidencias (audit.py)"]
    Verificador --> Ablacao["Benchmark e ablacao v1-v5 (benchmark.py)"]
    Auditoria --> Estimador["Estimador estratificado + IC95% (estimator.py)"]
    Estimador --> Figuras["Mapa e graficos reproduziveis (plots.py)"]
```

> **Nota sobre `checkpoints/` e pesos pré-treinados:** `computer-vision/checkpoints/tennis_probe_v5.pt` (`262 KB`, metadados em `tennis_probe_v5_meta.json`) contém o classificador PyTorch `ProbeQuadraTenis` treinado exclusivamente nos `30` blocos `dev` sobre embeddings `openai/clip-vit-base-patch32` (Hugging Face Hub, executado em CPU). O baseline geométrico-visual determinístico permanece disponível em `detector.py` para comparação na ablação (`v1..v3`).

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
│   │   ├── detector.py             # Baseline geometrico-visual rotacionado (v1..v3)
│   │   ├── train_probe.py          # Treino do ProbeQuadraTenis v5 no split dev (sem vazamento)
│   │   ├── neural_detector.py      # Detector neural v5 (hotspots + CLIP + probe + refino local)
│   │   ├── reconcile.py            # Conciliacao OSM + visual e deduplicacao
│   │   ├── verifier.py             # Verificador zero-shot CLIP em CPU e priorizacao de revisao
│   │   ├── benchmark.py            # Benchmark contra OSM e ablacao v1..v5
│   │   ├── audit.py                # Auditoria 1-a-1, metricas e galeria de evidencias visuais
│   │   ├── estimator.py            # Estimador estratificado municipal (Horvitz-Thompson + bootstrap)
│   │   ├── plots.py                # Geracao reproduzivel de mapa de cobertura e graficos
│   │   └── cli.py                  # Ponto de entrada unico do pipeline (--dry-run / --demo)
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

### Pipeline completo (aquisição, grade, detecção, conciliação, verificação e auditoria)
```bash
uv run --frozen python -m sp_tennis_courts.boundary
uv run --frozen python -m sp_tennis_courts.osm_baseline
uv run --frozen python -m sp_tennis_courts.imagery --piloto
uv run --frozen python -m sp_tennis_courts.grid
uv run --frozen python -m sp_tennis_courts.splits
uv run --frozen python -m sp_tennis_courts.batch_fetch --split splits_e_com_osm --workers 4
uv run --frozen python -m sp_tennis_courts.train_probe
uv run --frozen python -m sp_tennis_courts.neural_detector
uv run --frozen python -m sp_tennis_courts.reconcile
uv run --frozen python -m sp_tennis_courts.verifier
uv run --frozen python -m sp_tennis_courts.benchmark --incluir-v5
uv run --frozen python -m sp_tennis_courts.audit
uv run --frozen python -m sp_tennis_courts.estimator
uv run --frozen python -m sp_tennis_courts.plots
```

## Demo Guide

Para executar a demonstração completa ponta a ponta em diretório isolado (`computer-vision/outputs/demo/`, sem sobrescrever os resultados oficiais dos 60 blocos):

```bash
uv run --frozen python -m sp_tennis_courts.cli --demo
```

Para executar a demo sem a etapa zero-shot do CLIP (ambiente 100% offline sem cache do modelo):

```bash
uv run --frozen python -m sp_tennis_courts.cli --demo --sem-clip
```

Para apenas validar ambiente, definições congeladas e estrutura sem rodar o pipeline:

```bash
uv run --frozen python -m sp_tennis_courts.cli --dry-run
```

Ambas as execuções gravam logs estruturados em `computer-vision/logs/execucao_<timestamp>.log`. O relatório técnico consolidado está em [`computer-vision/report/relatorio_tecnico.md`](computer-vision/report/relatorio_tecnico.md) (com cópia PDF em [`computer-vision/report/relatorio_tecnico.pdf`](computer-vision/report/relatorio_tecnico.pdf)), e os rastros versionados incluem a demonstração completa da `v5` em [`computer-vision/report/logs/execucao_demo_v5.log`](computer-vision/report/logs/execucao_demo_v5.log) e o rastro inicial dos 60 blocos em [`computer-vision/report/logs/execucao_60_blocos.log`](computer-vision/report/logs/execucao_60_blocos.log).
