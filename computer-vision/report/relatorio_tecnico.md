# Relatório Técnico — Quadras de Tênis Descobertas em São Paulo

**Candidato:** Erique Silva  
**Desafio:** *How Many Outdoor Tennis Courts in São Paulo?* (CloudWalk × IMPA Tech)

---

## 1. Resposta à pergunta (estágio atual)

> **Formulação oficial com base apenas no que foi medido até aqui:**  
> Identificamos **`1`** quadra confirmada por tag explícita, **`62`** candidatas visuais ainda não revisadas e **`66`** casos incertos (total de **`129`** registros no inventário) na campanha aérea **GeoSampa `ORTO_RGB_2020`**, sobre **`14,6172 km²`** efetivamente processados (**`0,9609%`** do município de São Paulo, em `60` blocos estratificados).  
> O **total municipal exato** ainda não é publicado neste estágio porque falta concluir a anotação cega de referência (`referencia_auditoria.gpkg`) para medir omissões (`FN`), precisão e revocação, além de expandir a cobertura para o restante do município.

---

## 2. Definições operacionais e decisões técnicas

- **Território e regra de divisa:** Município de São Paulo (IBGE `3550308`), malha oficial IBGE Malhas API v3 com área medida de **`1.521,1739 km²`** em `EPSG:31983` (SIRGAS 2000 / UTM zona 23S). Quadras sobre a divisa são atribuídas ao município que contém seu centroide.
- **Período e sensor:** Ortofoto aérea RGB do GeoSampa (`geoportal:ORTO_RGB_2020`, resolução nativa `0,10 m` urbana / `0,20 m` rural, consultada a `0,25 m/px` via WMS `1.1.1` em `EPSG:31983`). A camada 2023/2024 não estava exposta no endpoint público WMS raster inspecionado, motivo pelo qual adotou-se a campanha de 2020 de forma explícita e reproduzível.
- **Unidade e classes:** Superfície física de jogo com marcação de tênis visível e descoberta (pública ou privada, inclusive em laje a céu aberto), contando separadamente cada quadra de um clube. Exclusões explícitas: cobertas (mesmo com laterais abertas), padel, beach tennis, futsal e piscinas. Sem revisão humana em `reviews.csv`, detecções visuais recebem classe `candidata` (`confianca >= 0,65`) ou `incerta` (`< 0,65`), reservando `confirmada` para revisão humana ou tag explícita `descoberta_provavel` no OSM.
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
4. **Processamento em lote nos `60` blocos (`600 m × 600 m` @ `0,25 m/px`):**
   - Cobertura: **`60/60`** blocos válidos (`60` `em_cache` na reexecução oficial registrada em `execucao_60_blocos.log`, após aquisição inicial de `57` baixados + `3` em cache), totalizando **`14,6172 km²`** (**`0,9609%`** de São Paulo).
   - Detector geométrico-visual: **`75`** detecções brutas (`69` `saibro`, `6` `quadra_rapida`) em ~`11 s` de tempo de relógio (`11:11:47 → 11:11:58` no log oficial).
   - Inventário conciliado (`computer-vision/outputs/courts.geojson`): **`129`** registros (`1` `confirmada`, `62` `candidata`, `66` `incerta`; origens: `73` `apenas_visual`, `54` `apenas_osm` e `2` `osm_e_visual`, sobre `56` candidatos OSM presentes nos 60 blocos).
   - Auditoria: `status = aguardando_referencia_anotada`, com **`4`** evidências visuais geradas exclusivamente em blocos `dev` (preservando a anotação cega dos 30 blocos de `auditoria`).

### 3.2 Hipóteses diagnósticas (não medidas diretamente)
- O baixo casamento entre o detector heurístico e o OSM (`2/56`) e a alta proporção de candidatos `saibro` (`69/75`) sugerem que limiares simples de cor RGB e retângulo confundem quadras de tênis com outras superfícies retangulares de tom semelhante (como telhados cerâmicos ou quadras de outros esportes). Essa hipótese precisa ser verificada durante a revisão em `reviews.csv` e na auditoria com `referencia_auditoria.gpkg`.

### 3.3 Extrapolações de custo computacional (projeções)
- A partir das taxas médias observadas no lote de `60` blocos (`~4,8 s` de tempo de relógio total e `~11,4 MB` em disco por bloco de `600 m × 600 m`), **estima-se por extrapolação linear** que:
  - Processar todos os `274` blocos com OSM levaria ~`22 min` e ~`3,1 GB`;
  - Processar todos os `6.479` blocos do município levaria ~`8,6 h` e ~`74 GB`.

---

## 4. Limitações e próximos passos

1. **Anotação cega e auditoria:** anotar manualmente no QGIS os `30` blocos exportados em `blocos_para_anotacao_cega.gpkg` para gerar `referencia_auditoria.gpkg` e rodar `python -m sp_tennis_courts.audit`, obtendo TP, FP, FN, Precisão, Revocação e MAE por bloco.
2. **Evolução do detector:** usar os `30` blocos `dev` anotados para treinar/ajustar um detector supervisionado compacto (mantendo o mesmo contrato `pixel -> EPSG:31983` e a mesma auditoria independente).
3. **Defasagem temporal:** `ORTO_RGB_2020` retrata a cidade em 2020; alterações posteriores não estão refletidas nesta campanha.
