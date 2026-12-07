# Relatório Técnico — Quadras de Tênis Descobertas em São Paulo

**Candidato:** Erique Silva  
**Desafio:** *How Many Outdoor Tennis Courts in São Paulo?* (CloudWalk × IMPA Tech)

---

## 1. Resposta à pergunta (estágio atual)

> **Formulação oficial com base apenas no que foi medido até aqui:**  
> Identificamos **`1`** quadra confirmada por tag explícita, **`12`** candidatas visuais aprovadas pelo verificador CLIP (ainda sem revisão humana) e **`77`** casos incertos — além de **`494`** propostas visuais descartadas pelo CLIP como `excluida` — totalizando **`584`** registros conciliados na campanha aérea **GeoSampa `ORTO_RGB_2020`**, sobre **`14,6172 km²`** efetivamente processados (**`0,9609%`** do município de São Paulo, em `60` blocos estratificados).  
> O **total municipal exato** ainda não é publicado neste estágio porque falta concluir a revisão humana dos `90` casos pendentes em `reviews.csv`, finalizar a anotação cega de referência (`referencia_auditoria.gpkg`) para medir omissões (`FN`), precisão e revocação, e expandir a cobertura / estimativa estratificada para o restante do município.

---

## 2. Definições operacionais e decisões técnicas

- **Território e regra de divisa:** Município de São Paulo (IBGE `3550308`), malha oficial IBGE Malhas API v3 com área medida de **`1.521,1739 km²`** em `EPSG:31983` (SIRGAS 2000 / UTM zona 23S). Quadras sobre a divisa são atribuídas ao município que contém seu centroide.
- **Período e sensor:** Ortofoto aérea RGB do GeoSampa (`geoportal:ORTO_RGB_2020`, resolução nativa `0,10 m` urbana / `0,20 m` rural, consultada a `0,25 m/px` via WMS `1.1.1` em `EPSG:31983`). A camada 2023/2024 não estava exposta no endpoint público WMS raster inspecionado, motivo pelo qual adotou-se a campanha de 2020 de forma explícita e reproduzível.
- **Unidade e classes:** Superfície física de jogo com marcação de tênis visível e descoberta (pública ou privada, inclusive em laje a céu aberto), contando separadamente cada quadra de um clube. Exclusões explícitas: cobertas (mesmo com laterais abertas), padel, beach tennis, futsal e piscinas. Sem revisão humana em `reviews.csv`, propostas visuais aprovadas pelo CLIP permanecem em `candidata`, casos ambíguos em `incerta` e rejeições `apenas_visual` do CLIP passam a `excluida` (preservando `classe_inicial` e qualquer decisão humana já registrada).
- **Grade e deduplicação:** Núcleos disjuntos de `500 m × 500 m` com `50 m` de sobreposição em cada borda (janelas de `600 m × 600 m`). Na conciliação, observações repetidas são fundidas se `IoU >= 0,30` ou distância entre centroides `<= 6,0 m`, preservando quadras contíguas (cujos centros distam ~`12–18 m`). Cada registro recebe `court_id` determinístico por hash do centroide arredondado (`SP_Q_<hash8>`).

---

## 3. Resultados medidos vs. hipóteses e extrapolações

### 3.1 Resultados medidos

1. **Linha de base cadastral no OpenStreetMap (Overpass API):**
   - `835` elementos na *bounding box*; **`663`** dentro do município de São Paulo (`656` polígonos e `7` pontos).
   - Por tag de cobertura: **`653`** `cobertura_desconhecida` (`98,5%`), **`8`** `descoberta_provavel` e **`2`** `coberta_excluida`.
   - Conclusão medida: o cadastro OSM sozinho não distingue quadras cobertas de descobertas e exige verificação visual.

2. **Grade municipal e splits estratificados:**
   - Grade: **`6.479`** blocos (`274` com candidato OSM e `6.205` sem candidato OSM), cobrindo exatamente **`1.521,1739 km²`**.
   - Splits (semente `42`): `15 dev_com_osm`, `15 dev_sem_osm`, `15 auditoria_com_osm` e `15 auditoria_sem_osm` (**`60`** blocos), com **`0`** pares vizinhos entre `dev` e `auditoria`.

3. **Piloto GeoSampa WMS (`250 m × 250 m` @ `0,25 m/px`):**
   - `3/3` imagens válidas, tamanho médio de **`1,9716 MB`** e latência média de **`0,655 s`**.

4. **Processamento em lote e inventário conciliado nos `60` blocos (`600 m × 600 m` @ `0,25 m/px`):**
   - Cobertura (`outputs/coverage_summary.json`): **`60/60`** blocos válidos (`baixado: 60` na execução oficial de `2026-12-07T15:42:43Z`), totalizando **`14,6172 km²`** (**`0,9609%`** de São Paulo).
   - Detector geométrico-visual rotacionado com subdivisão de clusters (`outputs/detector_summary.json`): **`529`** detecções brutas (`452` `saibro`, `77` `quadra_rapida`).
   - Inventário conciliado e filtrado (`outputs/inventory_summary.json` / `outputs/courts.geojson`): **`584`** registros (`1` `confirmada`, `12` `candidata`, `77` `incerta`, `494` `excluida`; origens: `528` `apenas_visual`, `55` `apenas_osm` e `1` `osm_e_visual`, sobre `56` candidatos OSM não cobertos no recorte), restando `90` registros na fila priorizada de `outputs/reviews.csv`.

5. **Verificador visual zero-shot CLIP (`openai/clip-vit-base-patch32` em CPU, `outputs/verifier_summary.json`):**
   - Avaliou todos os **`584`** recortes candidatos em **`7,626 s`** de tempo de relógio (`~13 ms/recorte`).
   - Veredictos globais: **`505`** `rejeitado_visual`, **`55`** `aprovado_visual` e **`24`** `incerto_visual`.
   - Classes preditas: **`468`** `telhado_ou_edificio`, **`58`** `quadra_tenis_descoberta`, **`33`** `vegetacao_ou_rua`, **`14`** `quadra_coberta` e **`11`** `outro_esporte`.
   - Entre os `529` candidatos visuais (`apenas_visual` + `osm_e_visual`): **`494`** rejeitados, **`18`** incertos e **`17`** aprovados.
   - Entre os `55` candidatos `apenas_osm` (a maioria sem tag `covered` no OSM): **`38`** aprovados pelo CLIP como `quadra_tenis_descoberta`, **`11`** rejeitados e **`6`** incertos — evidência direta de que a via visual zero-shot consegue triar a cobertura desconhecida do cadastro.

6. **Ablação automática de concordância contra o OSM (`outputs/ablation_summary.json`, `60` blocos):**

| Variante | Propostas | Casamentos OSM (`56`) | Fora do OSM | Taxa OSM | Tempo de relógio (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1_alinhado_eixos` | `50` | `0` | `50` | `0,0%` | `18,097` |
| `v2_rotacionado` | `227` | `1` | `226` | `1,79%` | `33,014` |
| `v3_rotacionado_subdividido` | `529` | `1` | `528` | `1,79%` | `33,133` |
| `v4_rotacionado_subdividido_clip_aprovado` | `17` | `1` | `16` | `1,79%` | `40,759` |
| `v4_rotacionado_subdividido_clip_aprovado_ou_incerto` | `35` | `1` | `34` | `1,79%` | `40,759` |

   - Ganho medido de filtragem: o CLIP reduziu as propostas visuais de `529` para `17` (**`96,79%`** de redução em `v4_rotacionado_subdividido_clip_aprovado`), preservando o casamento OSM e mantendo o custo de inferência em `7,626 s`.

7. **Auditoria (`outputs/metrics.json`):**
   - `status = aguardando_referencia_anotada`, com **`4`** evidências visuais geradas exclusivamente em blocos `dev` (`SP_007_091`, `SP_010_124`, `SP_017_053`, `SP_018_071`), preservando a anotação cega dos 30 blocos de `auditoria`.

### 3.2 Hipóteses diagnósticas (não medidas diretamente)
- **Baixa revocação do propositor heurístico sobre o OSM (`1/56` na versão atual):** enquanto o CLIP resolveu com alta eficiência a precisão da triagem (identificando `468` telhados/edifícios entre os falsos positivos e aprovando `38/55` quadras do OSM quando recortadas pelo polígono cadastrado), o propositor baseado em limiares RGB continua perdendo quase todas as quadras reais. A hipótese principal é que o relaxamento dos limiares RGB na v3 fundiu pisos de saibro/quadra com solo exposto, calçadas ou telhados adjacentes em componentes irregulares descartados pelos filtros de área/solidez, além de deixar de fora quadras de cimento cinza ou parcialmente sombreadas. Essa hipótese deve ser quantificada na auditoria cega com `referencia_auditoria.gpkg`.

### 3.3 Extrapolações de custo computacional (projeções)
- A partir das taxas médias observadas no lote de `60` blocos (`~4,8 s` de tempo de relógio total de download + detecção e `~11,4 MB` em disco por bloco de `600 m × 600 m`), **estima-se por extrapolação linear** que:
  - Processar todos os `274` blocos com OSM levaria ~`22 min` e ~`3,1 GB`;
  - Processar todos os `6.479` blocos do município levaria ~`8,6 h` e ~`74 GB`.

---

## 4. Limitações e próximos passos

1. **Anotação cega e auditoria:** anotar manualmente no QGIS os `30` blocos exportados em `blocos_para_anotacao_cega.gpkg` para gerar `referencia_auditoria.gpkg` e rodar `python -m sp_tennis_courts.audit`, obtendo TP, FP, FN, Precisão, Revocação e MAE por bloco.
2. **Revisão humana da fila filtrada (`90` itens):** concluir `reviews.csv` priorizado pelo CLIP (`17` `aprovado_visual` + `18` `incerto_visual` visuais + `55` `apenas_osm`) e publicar estimativa municipal estratificada com intervalo de confiança.
3. **Evolução do propositor de candidatos:** substituir a segmentação por cor RGB por um detector de objetos orientado pré-treinado ou ajustado nos `30` blocos `dev` (ex.: YOLO-OBB / DOTA ou open-vocabulary), mantendo o mesmo contrato `pixel -> EPSG:31983` e a mesma auditoria independente.
4. **Defasagem temporal:** `ORTO_RGB_2020` retrata a cidade em 2020; alterações posteriores não estão refletidas nesta campanha.
