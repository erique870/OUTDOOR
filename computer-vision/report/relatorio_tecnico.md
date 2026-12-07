# Relatório Técnico — Quadras de Tênis Descobertas em São Paulo

**Candidato:** Erique Silva  
**Desafio:** *How Many Outdoor Tennis Courts in São Paulo?* (CloudWalk × IMPA Tech)

---

## 1. Resposta à pergunta (estágio atual)

> **Formulação oficial com base apenas no que foi medido até aqui:**  
> Identificamos **`8`** quadras confirmadas por tag explícita no OSM, **`99`** candidatas visuais aprovadas pelo verificador CLIP (ainda sem revisão humana) e **`778`** casos incertos (incluindo **`469`** feições `apenas_osm` aprovadas visualmente pelo CLIP aguardando confirmação humana) — além de **`2.932`** propostas visuais descartadas pelo CLIP como `excluida` — totalizando **`3.817`** registros conciliados na campanha aérea **GeoSampa `ORTO_RGB_2020`**, sobre **`75,4486 km²`** efetivamente processados (**`4,9599%`** do município de São Paulo, em `304` blocos: `100%` dos `274` blocos `com_osm` + `30` blocos estratificados `sem_osm`).  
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

4. **Expansão de cobertura e inventário nos `304` blocos (`splits` + `100%` dos `274` blocos `com_osm`):**
   - Cobertura (`outputs/coverage_summary.json`): **`304/304`** blocos válidos (`baixado: 244`, `em_cache: 60`), totalizando **`75,4486 km²`** (**`4,9599%`** de São Paulo) e cobrindo todos os **`661`** candidatos OSM não cobertos do município.
   - Detector geométrico-visual rotacionado com subdivisão de clubes (`outputs/detector_summary.json`): **`3.175`** detecções brutas (`2.428` `saibro`, `747` `quadra_rapida`).
   - Inventário conciliado e filtrado (`outputs/inventory_summary.json` / `outputs/courts.geojson`): **`3.817`** registros (`8` `confirmada`, `99` `candidata`, `778` `incerta`, `2.932` `excluida`; origens: `3.156` `apenas_visual`, `642` `apenas_osm` e `19` `osm_e_visual`).

![Mapa de cobertura municipal e amostragem estratificada](figuras/mapa_cobertura_sp.png)

5. **Verificador visual zero-shot CLIP (`openai/clip-vit-base-patch32` em CPU, `outputs/verifier_summary.json`):**
   - Avaliou todos os **`3.817`** recortes candidatos em **`49,307 s`** de tempo de relógio (`~12,9 ms/recorte`).
   - Veredictos globais: **`3.046`** `rejeitado_visual`, **`608`** `aprovado_visual` e **`163`** `incerto_visual`.
   - Classes preditas: **`2.548`** `telhado_ou_edificio`, **`637`** `quadra_tenis_descoberta`, **`355`** `vegetacao_ou_rua`, **`161`** `quadra_coberta` e **`116`** `outro_esporte`.
   - Entre as `3.175` propostas visuais (`apenas_visual` + `osm_e_visual`): **`2.934`** rejeitadas, **`139`** aprovadas e **`102`** incertas.
   - Entre os `642` candidatos `apenas_osm` (praticamente todo o cadastro OSM de SP sem tag de cobertura): **`469`** aprovados pelo CLIP como `quadra_tenis_descoberta` (`73,1%`), **`112`** rejeitados (`17,4%`) e **`61`** incertos (`9,5%`).

![Distribuicao de classes e veredictos do CLIP](figuras/distribuicao_clip.png)

6. **Ablação automática de concordância contra o OSM (`outputs/ablation_summary.json`, `304` blocos / `661` feições OSM):**

| Variante | Propostas | Casamentos OSM (`661`) | Fora do OSM | Taxa OSM | Tempo de relógio (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1_alinhado_eixos` | `340` | `1` | `339` | `0,15%` | `84,978` |
| `v2_rotacionado` | `1.277` (`1277`) | `7` | `1.270` | `1,06%` | `189,319` |
| `v3_rotacionado_subdividido` | `3.175` (`3175`) | `19` | `3.156` | `2,87%` | `190,584` |
| `v4_rotacionado_subdividido_clip_aprovado` | `139` | `16` | `123` | `2,42%` | `239,891` |
| `v4_rotacionado_subdividido_clip_aprovado_ou_incerto` | `241` | `17` | `224` | `2,57%` | `239,891` |

   - Ganhos medidos na ablação:
     1. O retângulo mínimo rotacionado (`v2`) multiplicou por `7×` os casamentos com o OSM em relação à caixa alinhada aos eixos (`1 -> 7`).
     2. A subdivisão de clubes contíguos e tolerância à sombra (`v3`) elevou os casamentos de `7` para **`19`** (`19×` sobre `v1`, com apenas `1,3 s` adicionais de processamento).
     3. O filtro zero-shot CLIP (`v4`) reduziu o volume de propostas de `3.175` para **`139`** (**`95,62%`** de redução em `v4_rotacionado_subdividido_clip_aprovado`), revelando ainda **`123`** candidatas aprovadas **fora do cadastro OSM**.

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

Exemplo verificado diretamente entre a imagem, os arquivos intermediários e `outputs/courts.geojson`:
- **Registro:** `SP_Q_E14FFB8F` (`origem = osm_e_visual`, centroide WGS84 `(-46.66023, -23.59810)`).
- **Aquisição (`batch_fetch.py`):** bloco `SP_035_091`, janela `600 m × 600 m` a `0,25 m/px` da campanha `GeoSampa ORTO_RGB_2020`.
- **Proposta visual (`detector.py`):** polígono rotacionado detectado com `area_m2 = 793.1` e `confianca = 0.707`.
- **Conciliação (`reconcile.py`):** casado espacialmente com o polígono OSM `way/1465223049` (cuja tag de cobertura era desconhecida), recebendo `court_id` determinístico `SP_Q_E14FFB8F` e `classe_inicial = candidata`.
- **Verificação zero-shot (`verifier.py`):** recorte avaliado pelo `openai/clip-vit-base-patch32` como `quadra_tenis_descoberta` com `prob_tenis_clip = 0.9934` (`veredicto_clip = aprovado_visual`), mantendo `classe_final = candidata` e ordenando o item no topo da fila humana em `outputs/reviews.csv`.

---

## 5. Hipóteses diagnósticas e limitações

- **Gargalo principal do estudo:** embora o CLIP tenha resolvido com precisão a triagem de falsos positivos (identificando `2.548` telhados/edifícios e filtrando `95,62%` das propostas brutas), a revocação do propositor heurístico baseado em cor RGB continua baixa sobre o cadastro OSM (`19/661 = 2,87%`). A hipótese diagnóstica é que pisos acinzentados/cimento, quadras sob copa de árvores e fusão com solo exposto ao relaxar limiares RGB continuam escapando ao propositor por cor — ao contrário de quando o recorte vem do polígono OSM, em que o CLIP reconhece `73,1%` (`469/642`).
- **Pendências para publicação do número municipal exato:** concluir a anotação cega de `referencia_auditoria.gpkg` nos `30` blocos reservados (habilitando `TP`, `FP`, `FN`, Precisão, Revocação, MAE por bloco, o Caso 4 de omissão na galeria e a estimativa municipal estratificada com IC 95% em `municipal_estimate.json`) e revisar os itens pendentes em `reviews.csv`.
- **Defasagem temporal:** `ORTO_RGB_2020` retrata São Paulo em 2020; construções ou coberturas posteriores não estão refletidas nesta campanha.

---

## 6. Próximos passos prioritários

1. Anotar `referencia_auditoria.gpkg` nos `30` blocos reservados e executar `sp_tennis_courts.audit` + `sp_tennis_courts.estimator`.
2. Substituir o propositor heurístico por um detector de objetos orientado pré-treinado/ajustado nos `30` blocos `dev` (ex.: YOLO-OBB / DOTA), mantendo o mesmo contrato `pixel -> EPSG:31983` e a mesma auditoria independente.
3. Concluir a revisão humana dos itens filtrados em `outputs/reviews.csv` para consolidar o inventário confirmado.
