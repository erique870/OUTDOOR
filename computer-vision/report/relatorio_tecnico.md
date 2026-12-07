# Relatório Técnico — Quadras de Tênis Descobertas em São Paulo

**Candidato:** Erique Silva  
**Desafio:** *How Many Outdoor Tennis Courts in São Paulo?* (CloudWalk × IMPA Tech)

---

## 1. Resposta à pergunta (estágio atual)

> **Formulação oficial com base apenas no que foi medido até aqui:**  
> Identificamos **`8`** quadras confirmadas por tag explícita no OSM, **`3.283`** candidatas visuais aprovadas pelo verificador CLIP (ainda sem revisão humana) e **`1.831`** casos incertos (incluindo **`212`** feições `apenas_osm` aprovadas visualmente pelo CLIP aguardando confirmação humana) — além de **`3.186`** propostas visuais descartadas pelo CLIP como `excluida` — totalizando **`8.308`** registros conciliados na campanha aérea **GeoSampa `ORTO_RGB_2020`**, sobre **`75,4486 km²`** efetivamente processados (**`4,9599%`** do município de São Paulo, em `304` blocos: `100%` dos `274` blocos `com_osm` + `30` blocos estratificados `sem_osm`).  
> O **total municipal exato** ainda não é publicado neste estágio porque falta concluir a anotação cega de referência (`referencia_auditoria.gpkg`) para medir omissões (`FN`), precisão e revocação e liberar o estimador estratificado em `outputs/municipal_estimate.json`, além de concluir a revisão humana dos itens pendentes em `outputs/reviews.csv`.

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
   - Splits (semente `42`): `15 dev_com_osm`, `15 dev_sem_osm`, `15 auditoria_com_osm` e `15 auditoria_sem_osm` (`60` blocos iniciais), com **`0`** pares vizinhos entre `dev` e `auditoria`.

3. **Piloto GeoSampa WMS (`250 m × 250 m` @ `0,25 m/px`):**
   - `3/3` imagens válidas, tamanho médio de **`1,9716 MB`** e latência média de **`0,655 s`**.

4. **Expansão de cobertura e treino do detector neural `v5` (estritamente no split `dev`):**
   - Cobertura (`outputs/coverage_summary.json`): **`304/304`** blocos válidos (`baixado: 244`, `em_cache: 60`), totalizando **`75,4486 km²`** (**`4,9599%`** de São Paulo) e cobrindo todos os **`661`** candidatos OSM não cobertos do município.
   - Treino de `ProbeQuadraTenis` (`checkpoints/tennis_probe_v5.pt`, `checkpoints/tennis_probe_v5_meta.json`): treinado em `579` amostras (`160` positivos com augmentação geométrica + `419` negativos difíceis) extraídas exclusivamente dos `30` blocos `dev`. Na validação cruzada em 5 folds agrupada por `tile_id`, obteve **`98,03%`** de precisão, **`93,13%`** de revocação e **`95,51%`** de F1 *out-of-fold* (`tp_oof=149`, `fp_oof=3`, `fn_oof=11`).
   - Detector neural `v5` (`outputs/detector_summary.json`): **`8.154`** detecções brutas (`7.095` `quadra_rapida`, `1.059` `saibro`) nos `304` blocos.
   - Inventário conciliado e filtrado (`outputs/inventory_summary.json` / `outputs/courts.geojson`): **`7.962`** detecções visuais únicas conciliadas com `661` candidatos OSM, totalizando **`8.308`** registros (`8` `confirmada`, `3.283` `candidata`, `1.831` `incerta`, `3.186` `excluida`; origens: `7.646` `apenas_visual`, `346` `apenas_osm` e `316` `osm_e_visual`).

![Mapa de cobertura municipal e amostragem estratificada](figuras/mapa_cobertura_sp.png)

5. **Verificador visual zero-shot CLIP (`openai/clip-vit-base-patch32` em CPU, `outputs/verifier_summary.json`):**
   - Avaliou todos os **`8.308`** recortes candidatos em **`110,48 s`** de tempo de relógio (`~13,3 ms/recorte`).
   - Veredictos globais: **`3.522`** `aprovado_visual`, **`3.306`** `rejeitado_visual` e **`1.480`** `incerto_visual`.
   - Classes preditas: **`3.787`** `quadra_tenis_descoberta`, **`1.777`** `telhado_ou_edificio`, **`1.349`** `outro_esporte`, **`757`** `vegetacao_ou_rua` e **`638`** `quadra_coberta`.
   - Entre as `7.962` propostas visuais únicas (`apenas_visual` + `osm_e_visual`): **`3.310`** aprovadas (`41,6%`), **`1.441`** incertas (`18,1%`) e **`3.211`** rejeitadas (`40,3%`).
   - Entre os `346` candidatos `apenas_osm` restantes: **`212`** aprovados pelo CLIP como `quadra_tenis_descoberta` (`61,3%`), **`95`** rejeitados (`27,5%`) e **`39`** incertos (`11,3%`).

![Distribuicao de classes e veredictos do CLIP](figuras/distribuicao_clip.png)

6. **Ablação automática de concordância contra o OSM (`outputs/ablation_summary.json`, `304` blocos / `661` feições OSM):**

| Variante | Propostas | Casamentos OSM (`661`) | Fora do OSM | Taxa OSM | Tempo de relógio (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1_alinhado_eixos` | `340` | `1` | `339` | `0,15%` | `85,634` |
| `v2_rotacionado` | `1.277` (`1277`) | `7` | `1.270` | `1,06%` | `192,968` |
| `v3_rotacionado_subdividido` | `3.175` (`3175`) | `19` | `3.156` | `2,87%` | `193,49` |
| `v5_neural_probe` | `8.154` (`8154`) | `323` | `7.831` | `48,87%` | `1401,812` |
| `v5_neural_probe_clip_aprovado` | `3.310` (`3310`) | `263` | `3.047` | `39,79%` | `1512,292` |
| `v5_neural_probe_clip_aprovado_ou_incerto` | `4.751` (`4751`) | `291` | `4.460` | `44,02%` | `1512,292` |

   - Ganhos medidos na ablação:
     1. O retângulo mínimo rotacionado (`v2`) multiplicou por `7×` os casamentos com o OSM em relação à caixa alinhada aos eixos (`1 -> 7`), e a subdivisão de clubes contíguos (`v3`) levou a **`19`** (`19×` sobre `v1`).
     2. O detector neural **`v5_neural_probe`** deu um salto de **17×** sobre a melhor heurística RGB (`19 -> 323` casamentos OSM, **`48,87%`** de taxa de casamento sobre todas as `661` feições OSM de São Paulo), inclusive mantendo **`12/29` (`41,38%`)** estrito e **`16/29` (`55,17%`)** na região em medição *out-of-sample* nos `30` blocos inéditos de `auditoria` (`passo=24 m`).
     3. O filtro zero-shot CLIP (`v5_neural_probe_clip_aprovado`) reduziu o volume bruto da `v5` de `8.154` para **`3.310`** (**`59,41%`** de redução de falsos positivos), preservando `263` casamentos OSM (`39,79%`, ou `291` / `44,02%` incluindo incertos).

![Ablacao das variantes do detector e filtragem CLIP](figuras/ablacao_detector.png)

7. **Auditoria, galeria curada e estimador (`outputs/metrics.json` e `outputs/municipal_estimate.json`):**
   - `status = aguardando_referencia_anotada`, preservando a anotação cega dos `30` blocos de `auditoria` (incluindo os `15` `sem_osm` e `15` `com_osm`).
   - Estimador estratificado (`sp_tennis_courts.estimator`) pronto e validado sobre os estratos `com_osm` ($N_1 = 274$) e `sem_osm` ($N_2 = 6.205$, total $N = 6.479$) com Correção de População Finita e bootstrap estratificado.
   - Evidências curadas geradas fora do split `auditoria`:

| Caso 1: Acerto fora do OSM | Caso 2: Confusão filtrada pelo CLIP | Caso 3: Quadras adjacentes preservadas |
| :---: | :---: | :---: |
| ![Caso 1](evidencias/caso_1_acerto_fora_osm.png) | ![Caso 2](evidencias/caso_2_confusao_filtrada_clip.png) | ![Caso 3](evidencias/caso_3_quadras_adjacentes_clube.png) |

---

## 4. Rastreabilidade ponta a ponta (da ortofoto à tabela)

Exemplo verificado diretamente entre a imagem, o checkpoint e `outputs/courts.geojson`:
- **Registro:** `SP_Q_07A21642` (`origem = osm_e_visual`, centroide WGS84 `(-46.73696, -23.61542)`).
- **Aquisição (`batch_fetch.py`):** bloco `SP_019_087`, janela `600 m × 600 m` a `0,25 m/px` da campanha `GeoSampa ORTO_RGB_2020`.
- **Proposta neural (`neural_detector.py` + `checkpoints/tennis_probe_v5.pt`):** polígono rotacionado detectado com `area_m2 = 798.79` e `confianca = 0.918`.
- **Conciliação (`reconcile.py`):** casado espacialmente com o polígono OSM `way/681375019` (cuja tag de cobertura era desconhecida), recebendo `court_id` determinístico `SP_Q_07A21642` e `classe_inicial = candidata`.
- **Verificação zero-shot (`verifier.py`):** recorte avaliado pelo `openai/clip-vit-base-patch32` como `quadra_tenis_descoberta` com `prob_tenis_clip = 0.9969` (`veredicto_clip = aprovado_visual`), mantendo `classe_final = candidata` em `outputs/courts.geojson` e priorizado em `outputs/reviews.csv`.

---

## 5. Hipóteses diagnósticas e limitações

- **Balanço precisão vs. revocação após a `v5`:** o salto de `2,87%` para `48,87%` de casamento sobre o OSM resolveu o gargalo crítico de revocação em quadras com piso cinza, cimento ou sob sombra parcial. Porém, a varredura densa aumentou o volume de propostas fora do OSM (`3.047` pós-CLIP), incluindo casos residuais como pistas de atletismo com linhas paralelas ou janelas `fallback` de `24 m × 24 m` quando a segmentação local por cor falha sob sombra intensa.
- **Pendências para publicação do número municipal exato:** concluir a anotação cega de `referencia_auditoria.gpkg` nos `30` blocos reservados (habilitando `TP`, `FP`, `FN`, Precisão, Revocação, MAE por bloco, o Caso 4 de omissão na galeria e a estimativa municipal estratificada com IC 95% em `municipal_estimate.json`) e revisar os itens pendentes em `reviews.csv`.
- **Defasagem temporal:** `ORTO_RGB_2020` retrata São Paulo em 2020; construções ou coberturas posteriores não estão refletidas nesta campanha.

---

## 6. Próximos passos prioritários

1. Anotar `referencia_auditoria.gpkg` nos `30` blocos reservados e executar `sp_tennis_courts.audit` + `sp_tennis_courts.estimator`.
2. Concluir a revisão humana dos itens priorizados em `outputs/reviews.csv` para consolidar o inventário confirmado.
3. Substituir o *fallback* quadrado da `v5` por um regressor de caixas orientadas (*OBB*, ex.: YOLO-OBB ajustado nos blocos `dev` + `expansao_com_osm` exceto `auditoria`) para elevar ainda mais a precisão geométrica sem depender de segmentação local por cor.
