# Relatório Técnico — Quadras de Tênis Descobertas em São Paulo

**Candidato:** Erique Silva  
**Desafio:** *How Many Outdoor Tennis Courts in São Paulo?* (CloudWalk × IMPA Tech)

---

## 1. Definições e recorte operacional

- **Território:** Município de São Paulo (código IBGE `3550308`, malha oficial IBGE Malhas API v3, área medida de **`1.521,1739 km²`** em `EPSG:31983`). Quadras na divisa são atribuídas ao município que contém seu centroide.
- **Período e sensor:** Ortofoto aérea RGB do GeoSampa (`geoportal:ORTO_RGB_2020`, resolução nativa `0,10 m` urbana / `0,20 m` rural, consultada a `0,25 m/px` via WMS `1.1.1` em `EPSG:31983`).
- **Unidade de contagem:** superfície física de jogo com marcação de tênis visível e descoberta (pública ou privada, inclusive em laje a céu aberto), contando cada quadra de um clube separadamente.
- **Exclusões explícitas:** quadras cobertas (mesmo com laterais abertas), padel, beach tennis, futsal e piscinas. Casos inconclusivos são classificados como `incerta`.

---

## 2. Linha de base cadastral e arquitetura da grade

1. **OpenStreetMap (Overpass API):**
   - `835` elementos na *bounding box*; **`663`** dentro do município de São Paulo (`656` polígonos e `7` pontos).
   - Distribuição por tag de cobertura: **`653`** `cobertura_desconhecida` (`98,5%`), **`8`** `descoberta_provavel` e **`2`** `coberta_excluida`.
   - Conclusão: o cadastro OSM sozinho não distingue quadras cobertas de descobertas e exige verificação visual.
2. **Grade municipal (`computer-vision/src/sp_tennis_courts/grid.py`):**
   - **`6.479`** blocos determinísticos de `500 m × 500 m` de núcleo único (`50 m` de sobreposição em cada borda → janelas de `600 m × 600 m`), cobrindo exatamente **`1.521,17 km²`** sem sobreposição entre núcleos.
   - `274` blocos com candidato OSM e `6.205` blocos sem candidato OSM.
3. **Divisão geográfica (`computer-vision/src/sp_tennis_courts/splits.py`):**
   - Amostra estratificada (semente `42`): `15 dev_com_osm`, `15 dev_sem_osm`, `15 auditoria_com_osm` e `15 auditoria_sem_osm` (**`60` blocos**), com **`0` pares vizinhos** entre `dev` e `auditoria`.

---

## 3. Resultados medidos no recorte de demonstração (`dev`, 3 blocos)

No recorte inicial validado ponta a ponta (`0,75 km²`, `0,0493%` do município):
- **Piloto GeoSampa WMS (`250 m × 250 m` @ `0,25 m/px`):** `3/3` imagens válidas, média de `1,9716 MB` e latência média de `0,655 s`.
- **Download em lote (`600 m × 600 m` @ `0,25 m/px`):** `3/3` blocos válidos (`em_cache` na reexecução com retomada).
- **Detector geométrico-visual:** `4` detecções brutas (`3 saibro`, `1 quadra_rapida`).
- **Inventário conciliado (`computer-vision/outputs/courts.geojson`):** `5` registros totais no recorte (`3 confirmada`, `2 incerta`; sendo `4 apenas_visual` e `1 apenas_osm`).
- **Auditoria independente:** pipeline implementado (`avaliar_deteccoes` com pareamento 1-a-1, TP/FP/FN, Precisão, Revocação, erro assinado e MAE por bloco), aguardando a anotação de referência em `referencia_auditoria.gpkg` para fechar os números municipais completos; `3` evidências PNG geradas em `computer-vision/report/evidencias/`.

---

## 4. Limitações e próximos passos

- **Cobertura atual:** o fluxo completo foi executado e validado nos primeiros `3` blocos de desenvolvimento; expandir para os `60` blocos de `dev`/`auditoria` (~`39 s` de download estimado no WMS à taxa observada) e posteriormente aos `274` blocos com OSM + amostra estratificada dos `6.205` blocos sem OSM permite publicar a estimativa municipal com intervalo de confiança.
- **Detector heurístico:** sensível a variações extremas de cor de piso ou oclusão por copas de árvores; o próximo passo natural é usar os blocos `dev` rotulados para ajustar um detector leve (ex.: YOLO compacto) mantendo o mesmo contrato `pixel -> EPSG:31983` e a mesma auditoria independente.
- **Defasagem temporal:** `ORTO_RGB_2020` reflete o aerolevantamento de 2020; alterações posteriores permanecem separadas do inventário desta campanha.
