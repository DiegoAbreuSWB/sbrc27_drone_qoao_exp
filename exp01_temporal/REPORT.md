# EXP-01 (HPC-01) — Adaptação temporal do QAOA em redes dinâmicas de UAVs

SBRC 2027, contribuição C2 (TA-QAOA). Branch `sbrc2027-ta-qaoa`, pasta `exp01_temporal/`, execução
local em 2026-12-14.

**Rótulos.**
- **[SIM-ID]**: simulação ideal por vetor de estado, com treinamento por amostragem (256 shots por
  avaliação; não circular).
- **[CLÁSS]**: referências clássicas.
- Não há simulação ruidosa [SIM-R], hardware nem IBM Quantum neste experimento.

**Fontes dos números.** Todo número deste relatório foi lido de arquivos produzidos pelo código desta
pasta. A fonte aparece entre parênteses, com caminhos relativos a `exp01_temporal/`. Abreviações:
`A/` = `results/standard/analysis/`, `A/S/` = `A/statistics/`, `A/T/` = `A/tables/`.

## 0. Resumo executivo

1. **H1 (não inferioridade TA vs `always`, margem de 10%) foi satisfeita nas 4 células** (problema ×
   ansatz) [SIM-ID]. TA-QAOA usou de 92% a 95% menos avaliações de circuito (`A/S/noninferiority.csv`).
2. **O mecanismo adaptativo quase não foi exercido em S0–S6, e TA-QAOA ≈ `frozen`.** Fora a janela 0,
   houve:
   - canais/standard: 1 FULL em 2660 decisões;
   - canais/warm: nenhuma atualização;
   - offloading/standard: 84 FULL e 2 PARTIAL (3,2%), todos nas janelas de evento;
   - offloading/warm: 4 PARTIAL.

   Nenhuma diferença TA vs `frozen` em p_quality5 é significativa (p_Holm = 1 nas 4 células).
   **A política adaptativa não trouxe benefício mensurável de qualidade em relação a congelar os
   parâmetros.**
3. **Congelar já basta na média agrupada.** `frozen` é não inferior em 3 de 4 células. Em
   offloading/standard, falha por 0,0007 ponto percentual: limite inferior relativo −10,0007%, contra
   −9,59% do TA. Essa diferença não é robusta.
4. **Q2: a deriva do QUBO é um indicador fraco da perda de reuso.** O Spearman ficou ≤ 0,08 na DEV e
   ≤ 0,08 na VAL para os indicadores escolhidos, agrupando os dois ansätze; o máximo entre todos os
   indicadores e ansätze, agrupando os cenários, foi 0,116. A H5 é formalmente satisfeita (IC > 0 na VAL), mas o
   efeito é praticamente desprezível.
5. **Q4: TA > LR-QAOA no ansatz standard** nos dois problemas, com significância após Holm. Para o
   warm a diferença não é significativa. O LR-QAOA não gasta avaliações por trajetória.
6. **Achado não previsto.** A política `partial` (20 avaliações por janela, a partir dos ângulos
   atuais) **supera** `always` (120 avaliações do zero por janela) em 3 de 4 células; por exemplo,
   +12,6% em offloading/standard, IC95% [+6,9%, +19,1%].
7. **Saturação do tamanho (8 qubits).** A decisão implantada (256 shots + refinamento 1-flip) atinge
   gap ≈ 0 para todas as políticas, inclusive `p0`. Após o refinamento, o controle `p0` supera o QAOA
   treinado em canais. O experimento informa a dinâmica de adaptação de parâmetros, **não** uma
   vantagem quântica.
8. **Implicação para C2.** A alegação de que o TA-QAOA adaptativo preserva a qualidade "graças à
   adaptação" não é sustentada. O que é sustentado nesse regime ([SIM-ID], n = 8, p = 2):
   - reusar ângulos é não inferior a retreinar, com ~95% menos avaliações;
   - o gatilho por indicador funciona como detector de eventos estruturais (offloading);
   - o ajuste fino curto contínuo é melhor primitiva que retreinar do zero.

   Ver a seção 6.

## 1. Desenho experimental (congelado em `preregistration.json`, 2026-12-14T13:16:26Z)

### 1.1 Problemas (8 qubits; 6 a 8 no S7)

- **Canais (reconfiguração de 2 canais, 8 enlaces).** É o QUBO do C2, construído por
  `uav_channel_reconfiguration/model.py::build_model`, com interferência ponderada por prioridade e
  custo de troca em relação à atribuição em operação. As quatro famílias geométricas (`spread`,
  `clustered`, `corridor`, `crossing`) não foram alteradas. O S0 é réplica bit a bit de
  `effectiveness_study/channels.py::long_trajectory`: posições, sombreamento e a sequência de QUBOs do
  C2 são verificados em `test_exp01.py`.
- **Offloading temporal (8 tarefas, 2 drones, 2 servidores de borda, 8 slots, capacidade 1).** É
  construído sobre `complexity_study/models.coupled_instance(8, seed)` e usa a mesma penalidade exata
  de capacidade 1, P = Σ|custo linear| + 1. A cada janela recalculam-se:
  - o custo de cada opção (`base.assignment_cost` × demanda);
  - um termo de latência de uplink, com a taxa de Shannon do enlace drone→borda (2,4 GHz, expoente
    2,2, NF 7 dB, 18 a 23 dBm, 1 MHz, carga de 2 a 8 Mbit, peso de 5 unidades por slot de 0,25 s);
  - o custo de migração, de 5 unidades por troca de colocação;
  - a duração, igual a ceil(dur0 × demanda / capacidade).

  Em indisponibilidade de enlace, a opção de borda cai para a nuvem. Sem os termos temporais, o
  construtor reproduz o payload de `coupled_instance` (`test_exp01.py`).

### 1.2 Trajetórias

Cada trajetória tem 20 janelas de 2 s (40 s), com eventos nas janelas 7 e 14, as mesmas do estudo
temporal original. O desenho é pareado e em malha aberta, como no C2: a atribuição em operação da
janela t+1 é o incumbente clássico mais busca local de 1-flip da janela t, igual para todas as
políticas. Assim, todas as políticas veem a mesma sequência de QUBOs, e as comparações são pareadas
por trajetória.

### 1.3 Cenários (unidades físicas; justificativas completas em `preregistration.json`)

| Cenário | Canais | Offloading |
|---|---|---|
| S0 original, mobilidade suave | aceleração aleatória σ=0,2 m/s², \|a\|≤0,5 m/s², \|v\|≤10 m/s; sombreamento re-sorteado (σ=3 dB) nas janelas 7 e 14 | mesma cinemática; SNR do uplink varia com a geometria |
| S1 mobilidade moderada | σ=0,8 m/s², \|a\|≤2 m/s², \|v\|≤20 m/s | idem |
| S2 mobilidade intensa | σ=2 m/s², \|a\|≤5 m/s², \|v\|≤30 m/s (até 60 m por janela) | idem |
| S3 interferência abrupta | eventos de sombreamento com σ=8 dB (LOS→NLOS, 3GPP TR 38.901) | piso de ruído+interferência de uma BS +15 dB nas janelas 7–13 e da outra a partir da 14 |
| S4 indisponibilidade temporária | 2 enlaces fora por 3 janelas (6 s), a partir das janelas 7 e 14 (não escalonados) | 2 uplinks fora por 3 janelas (fallback para a nuvem) |
| S5 mudança de demanda | 3 enlaces viram críticos (prioridade 1→8, deadline 150→60 ms, carga ×2) nas janelas 7–13 | demanda computacional ×2 em 3 tarefas nas janelas 7–13 |
| S6 capacidade ↓/↑ | potência de 3 drones ×0,5 (−3 dB) nas janelas 7–13 e ×2 (+3 dB) a partir da 14 | 1 servidor de borda a 0,5× nas janelas 7–13 e a 2× a partir da 14 |
| S7 (exploratório) entrada/saída | 2 enlaces ausentes no início entram em 7 e 10; 1 sai em 14 (6→7→8→7 variáveis) | idem para tarefas |

Nos cenários S3 a S7, os eventos vêm de um fluxo aleatório separado; a cinemática e o sombreamento
são os mesmos do S0 para a mesma semente. Variantes de intensidade (S1h, S2x, S3x, S4x, S5x, S6x)
estão definidas e pré-registradas apenas para o perfil `extended` (HPC), que não foi executado aqui.

### 1.4 QAOA, treinamento e políticas [SIM-ID]

O QAOA usa p=2 com dois ansätze: `standard` (mixer X, |+⟩) e `warm` (warm-start com ε=0,1 a partir
da atribuição em operação). O treinamento por amostragem usa `qaoa_core.train` (COBYLA, 256 shots
por avaliação, objetivo igual à média amostral do custo):

- **FULL:** 120 avaliações, com partidas {cronograma LR-QAOA, rampa, aleatória}. O resultado é
  guardado em cache por (janela, ansatz) e compartilhado por todas as políticas que retreinam por
  completo; os custos são contabilizados para cada política.
- **PARTIAL:** 20 avaliações a partir dos ângulos atuais.

Cada janela também consome 256 shots de decisão em todas as políticas.

| Política | Regra |
|---|---|
| `always` | FULL em toda janela |
| `frozen` | FULL na janela 0, depois reuso |
| `periodic5` | FULL a cada 5 janelas |
| `drift20pct` | FULL quando D_frob(Q_t, Q_ref) ≥ 0,20 (limiar fixo, não calibrado) |
| `partial` | FULL na janela 0, PARTIAL nas demais |
| `ta_<ind>` | TA-QAOA: I(Q_t, Q_ref) ≥ τ2 → FULL; τ1 ≤ I < τ2 → PARTIAL; senão reuso. Q_ref é o QUBO da última atualização. As 7 variantes rodam na validação |
| `ta_qaoa` | primária: `ta_<indicador escolhido>` de cada problema |
| `lr_qaoa` | LR-QAOA sem treino; (Δγ, Δβ) via `qaoa_core.variants.select_lr_delta` em problemas DEV fixos (janelas 0 e 10 da trajetória DEV k=0 de S0–S6) |
| `p0` | controle sem evolução (só o estado inicial) |
| clássicos [CLÁSS] | exato por janela (enumeração); incumbente; incumbente + busca local de 1-flip |

### 1.5 Indicadores candidatos (I(Q_t, Q_ref))

- `frob`: ‖Q_t − Q_ref‖_F / ‖Q_ref‖_F, o indicador do C2.
- `frob_scaled`: o mesmo, sobre Q/max|coef|.
- `linear` e `quadratic`: variação relativa dos termos lineares e dos acoplamentos.
- `structural`: distância de Jaccard dos suportes com sinal.
- `degradation`: melhoria relativa, por 1-flip, do incumbente de referência sob Q_t.
- `operational`: variação RMS (dB) das entradas operacionais (potência recebida, prioridade e carga
  nos canais; SNR, demanda e capacidade no offloading).

### 1.6 Regra de calibração (somente DEV, S0–S6 agrupados; o rótulo do cenário nunca é usado)

1. **Perda realizada de reuso**, para todo par s<t de uma trajetória:
   L = [p_q5_t(ângulos treinados em t) − p_q5_t(ângulos treinados em s)] / M_a, onde M_a é a média
   DEV de p_q5 da política `always` para o ansatz a.
2. **Escolha do indicador:** o de maior Spearman(I, L), agrupando os dois ansätze.
3. **Limiares:** por ansatz, ajusta-se uma regressão isotônica crescente de L em I.
   - τ1 = menor I com perda ajustada ≥ 0,05 (metade da margem);
   - τ2 = menor I com perda ajustada ≥ 0,10 (a margem);
   - nível nunca atingido → τ = ∞.

### 1.7 Métricas e testes

- **Primária:** `p_quality5`, a probabilidade por shot de cair a até 5% do ótimo da janela, sobre a
  distribuição bruta. Calcula-se a média das 20 janelas por trajetória de VALIDAÇÃO e analisa-se por
  problema e ansatz.
- **Conjunto confirmatório:** VAL S0–S6 agrupados; os resultados por cenário são secundários.
- **Secundárias:**
  - avaliações, shots e tempo de treino/decisão;
  - contagens de FULL/PARTIAL/reuso;
  - `p_quality5` após o refinamento de 1-flip comum;
  - p_opt, p_viável, energia normalizada e gap esperado do melhor de 256 shots;
  - gap da decisão realizada com 256 shots;
  - métricas operacionais: deadline, enlaces críticos e taxa nos canais; deadline e fração na borda
    no offloading.
- **Hipóteses:**
  - H1: não inferioridade de `ta_qaoa` vs `always`, com o IC95% bootstrap (10.000 reamostras) de
    mean(TA − always) acima de −0,10 × mean(always); são 4 testes.
  - H2: `ta_qaoa` usa menos avaliações (Wilcoxon).
  - H3: `ta_qaoa` vs `lr_qaoa`, bicaudal.
  - H4: a perda de `frozen` cresce com a intensidade.
  - H5: Spearman do indicador escolhido > 0 na VAL, com IC por bootstrap de clusters de trajetória.
  - H6: `ta_qaoa` vs `p0`.
  - H7: contagem de decisões.
- **Testes:** Wilcoxon pareado bicaudal com correção de Holm dentro de cada família
  (problema × ansatz × métrica).

### 1.8 Tamanhos (perfil `standard`) e sementes

| Conjunto | Canais | Offloading |
|---|---|---|
| DEV (calibração), S0–S6 | 3 por família × 4 famílias × 7 = 84 trajetórias (sementes 71xxxxxx) | 12 × 7 = 84 (81xxxxxx) |
| VAL confirmatório, S0–S6 | 5 por família × 4 × 7 = 140 (72xxxxxx) | 20 × 7 = 140 (82xxxxxx) |
| VAL exploratório, S7 | 3 × 4 = 12 | 12 |

A regra de sementes é: canais = 70.000.000 + 1.000.000·split + 10.000·cenário + 1.000·família + k;
offloading = 80.000.000 + 1.000.000·split + 10.000·cenário + k (split dev=1, val=2). Todas as
execuções anteriores ao pré-registro usaram apenas sementes DEV, conforme `smoke_declaration.json`,
incorporado ao pré-registro. O SHA-256 de todo o código está em `preregistration.json`.

## 2. Execução

| Etapa | Início (UTC) | Fim (UTC) | Observação |
|---|---|---|---|
| testes de consistência (`test_exp01.py`) | antes do pré-registro | — | 3/3 ok; reexecutados após a rodada, ainda ok |
| smoke, tentativa 1 | — | — | falhou: janela de offloading S6 sem estado viável. Arquivada em `results/smoke_attempt1_discarded/` e `logs/smoke_attempt1_discarded.log` |
| smoke, tentativa 2 | — | — | 30 tarefas completas (`results/smoke/`, `logs/smoke_run2.log`, `logs/smoke_analyze.log`) |
| pré-registro congelado | 2026-12-14T13:16:26Z | — | `preregistration.json` (SHA-256 eca57a75…) |
| standard: DEV (168 tarefas) | 13:16:31 | 13:29:28 | calibração escrita às 13:29:28 (SHA-256 93ffc0d2…) |
| standard: VAL (304 tarefas) | 13:29:28 | 14:09:21 | 4 workers |
| standard: análise | 14:09:38 | 14:23:08 | `results/standard/analysis/` |

- **Tempo total da rodada standard:** 66,6 min de parede (`logs/standard_start.txt` 13:16:31Z →
  `logs/standard_end.txt` 14:23:10Z). A soma dos tempos de tarefa foi de 12.583 s, cerca de 3,5 h em
  um núcleo (`results/standard/manifest.json`, `total_task_wall_s`).
- **Integridade do código:** o SHA-256 de todos os `.py` no manifesto é igual ao do pré-registro, e o
  código atual também confere. Não houve alteração de código depois do congelamento.
- **Determinismo:** duas tarefas de VAL foram reexecutadas em processo novo
  (`val__offloading__S5__off__val003__82050003` e `val__channels__S2__corridor__val001__72022001`). Os
  resultados saíram idênticos aos JSON armazenados, exceto pelos campos de tempo de parede.

## 3. Calibração DEV (fonte: `calibration/standard.json` = `results/standard/calibration.json`)

| Problema | Indicador escolhido | Spearman DEV (ambos ansätze) por indicador | M_a (p_q5 médio de `always`, DEV) |
|---|---|---|---|
| canais | **operational** | frob 0,011; frob_scaled 0,033; linear 0,012; quadratic 0,006; structural −0,004; degradation 0,017; **operational 0,036** | standard 0,0944; warm 0,4485 |
| offloading | **degradation** | frob 0,057; frob_scaled 0,054; linear 0,057; quadratic 0,060; structural 0,075; **degradation 0,080**; operational 0,026 | standard 0,0372; warm 0,4926 |

Base da calibração: 84 trajetórias e 15.960 pares por problema.

**Limiares (τ1, τ2) do indicador escolhido**, por isotônica sobre a DEV:

| Problema | Ansatz | Limiares |
|---|---|---|
| canais | standard | operational, τ1 = 14,08 dB e τ2 = 14,27 dB (quase no máximo observado) |
| canais | warm | τ1 = τ2 = ∞: a perda ajustada nunca chega a 5% |
| offloading | standard | degradation, τ1 = 0,128 e τ2 = 0,140 |
| offloading | warm | τ1 = 10,32 e τ2 = ∞ |

**LR-QAOA:** (Δγ, Δβ) foi de (4,1179, −0,5676) e (2,9330, −0,5676) em canais (standard e warm), e
de (2,0891, −0,5676) e (1,4879, −0,5676) no offloading. Cada calibração custou 4032 avaliações por
ansatz e problema, gastas uma única vez nos problemas DEV; esse custo **não** entra na contagem por
trajetória.

## 4. Resultados confirmatórios (VAL, S0–S6 agrupados; 140 trajetórias por célula) [SIM-ID]

### 4.1 Hipótese primária H1: não inferioridade vs `always` (fonte: `A/S/noninferiority.csv`)

Δ rel. = (política − always)/always em p_quality5. O IC95% é bootstrap percentil com 10.000
reamostras, dividido por mean(always). Não inferior ⇔ IC inf > −10%.

| Problema | Ansatz | Política | p_q5 política | p_q5 always | Δ rel. | IC95% rel. | Não inferior | Aval./traj. | Redução de aval. |
|---|---|---|---|---|---|---|---|---|---|
| canais | standard | **ta_qaoa** | 0,0965 | 0,0983 | −1,81% | [−3,05%, −0,71%] | sim | 119,5 | 95,0% |
| canais | warm | **ta_qaoa** | 0,4157 | 0,4238 | −1,90% | [−3,68%, −0,75%] | sim | 118,4 | 95,0% |
| offloading | standard | **ta_qaoa** | 0,0501 | 0,0527 | −4,96% | [−9,59%, −0,56%] | sim | 190,2 | 92,0% |
| offloading | warm | **ta_qaoa** | 0,5275 | 0,5285 | −0,19% | [−0,85%, +0,60%] | sim | 119,1 | 95,0% |
| canais | standard | frozen | 0,0965 | 0,0983 | −1,82% | [−3,05%, −0,71%] | sim | 118,7 | 95,0% |
| canais | warm | frozen | 0,4157 | 0,4238 | −1,90% | [−3,68%, −0,75%] | sim | 118,4 | 95,0% |
| offloading | standard | frozen | 0,0500 | 0,0527 | −5,08% | [−10,00%, −0,38%] | **não** (−10,0007%) | 118,5 | 95,0% |
| offloading | warm | frozen | 0,5273 | 0,5285 | −0,22% | [−0,90%, +0,58%] | sim | 118,5 | 95,0% |
| canais | standard | lr_qaoa | 0,0915 | 0,0983 | −6,88% | [−7,86%, −5,97%] | sim | 0 | 100% |
| canais | warm | lr_qaoa | 0,4211 | 0,4238 | −0,63% | [−0,79%, −0,48%] | sim | 0 | 100% |
| offloading | standard | lr_qaoa | 0,0469 | 0,0527 | −11,00% | [−15,42%, −7,22%] | **não** | 0 | 100% |
| offloading | warm | lr_qaoa | 0,5226 | 0,5285 | −1,11% | [−1,58%, −0,68%] | sim | 0 | 100% |
| canais | standard | partial | 0,1012 | 0,0983 | +2,93% | [+0,73%, +5,04%] | sim | 498,7 | 79,0% |
| canais | warm | partial | 0,4134 | 0,4238 | −2,44% | [−4,03%, −1,14%] | sim | 498,4 | 78,9% |
| offloading | standard | partial | 0,0593 | 0,0527 | +12,59% | [+6,94%, +19,05%] | sim | 498,5 | 78,9% |
| offloading | warm | partial | 0,5417 | 0,5285 | +2,49% | [+1,70%, +3,34%] | sim | 498,5 | 79,0% |
| canais | standard | periodic5 | 0,0975 | 0,0983 | −0,84% | [−1,49%, −0,24%] | sim | 474,8 | 80,0% |
| canais | warm | periodic5 | 0,4209 | 0,4238 | −0,68% | [−1,34%, −0,19%] | sim | 473,9 | 80,0% |
| offloading | standard | periodic5 | 0,0520 | 0,0527 | −1,37% | [−4,13%, +1,50%] | sim | 473,7 | 80,0% |
| offloading | warm | periodic5 | 0,5279 | 0,5285 | −0,11% | [−0,47%, +0,25%] | sim | 473,7 | 80,0% |
| canais | standard | drift20pct | 0,0983 | 0,0983 | +0,03% | [−0,58%, +0,60%] | sim | 734,2 | 69,0% |
| canais | warm | drift20pct | 0,4216 | 0,4238 | −0,52% | [−0,98%, −0,14%] | sim | 732,7 | 69,0% |
| offloading | standard | drift20pct | 0,0514 | 0,0527 | −2,55% | [−6,95%, +1,60%] | sim | 241,3 | 89,8% |
| offloading | warm | drift20pct | 0,5259 | 0,5285 | −0,50% | [−1,37%, +0,40%] | sim | 241,5 | 89,8% |

A política `always` usa em média de 2366 a 2371 avaliações por trajetória, e não 2400, porque o
COBYLA às vezes termina antes do orçamento. As 7 variantes `ta_<indicador>` também são não inferiores
em todas as células, com 118 a 238 avaliações (mesmo arquivo).

### 4.2 Decisões do TA-QAOA (H7; fonte: `A/T/ta_decision_counts.csv`, `A/summary.json`)

| Célula | FULL | PARTIAL | reuso | Atualizações além da janela 0 |
|---|---|---|---|---|
| canais/standard (operational) | 141 | 0 | 2659 | 1 FULL (S2) em 2660 decisões |
| canais/warm (operational, τ = ∞) | 140 | 0 | 2660 | nenhuma |
| offloading/standard (degradation) | 224 | 2 | 2574 | S4: 24 FULL; S5: 29 FULL + 1 PARTIAL; S6: 31 FULL + 1 PARTIAL; nenhuma em S0–S3 |
| offloading/warm (degradation) | 140 | 4 | 2656 | S5: 2 PARTIAL; S6: 2 PARTIAL |

No offloading/standard, as atualizações acontecem exatamente nas janelas dos eventos: 7, 10, 14 e
17 em S4 (início e fim das quedas de enlace), e 7 e 14 em S5 e S6 (figura `A/figures/F2_decisions_offloading`).
O indicador `degradation` funciona, portanto, como **detector de eventos estruturais**.

### 4.3 Testes pareados TA vs demais políticas (Wilcoxon bicaudal com Holm; fonte: `A/S/tests_ta_vs_policies_pooled.csv`)

p_quality5 (Δ = TA − controle; IC95% bootstrap; contagem TA>/=/TA<):

| Célula | vs always | vs frozen | vs lr_qaoa | vs partial | vs p0 |
|---|---|---|---|---|---|
| canais/standard | −0,00178 [−0,00300, −0,00069]; 52/0/88; p_H = 0,024 | +1×10⁻⁶; 1/139/0; p_H = 1 | **+0,00497** [0,00352, 0,00639]; 114/3/23; p_H = 2×10⁻¹⁴ | −0,00466; p_H = 1,1×10⁻⁴ | +0,0842; 140/0/0; p_H = 1,4×10⁻²³ |
| canais/warm | −0,00805 [−0,0156, −0,0032]; 63/0/77; p_H = 0,67 | 0; 0/140/0; p_H = 1 | −0,00537 [−0,0128, −0,0007]; 87/2/51; p_H = 1 | +0,00227; p_H = 1 | +0,1588; 139/0/1; p_H = 1×10⁻²² |
| offloading/standard | −0,00262 [−0,00505, −0,00030]; 63/0/77; p_H = 0,21 | +6×10⁻⁵ [−7×10⁻⁴, 9×10⁻⁴]; 23/93/24; p_H = 1 | **+0,00318** [0,00107, 0,00590]; 92/1/47; p_H = 7,8×10⁻⁴ | −0,00925; p_H = 4,6×10⁻⁶ | +0,0421; 139/0/1; p_H = 1,5×10⁻²³ |
| offloading/warm | −0,00100 [−0,00447, +0,00315]; 73/0/67; p_H = 1 | +1,6×10⁻⁴; 2/136/2; p_H = 1 | +0,00486 [0,00093, 0,00995]; 80/4/56; p_H = 0,15 | −0,01416; p_H = 3,5×10⁻⁹ | +0,1835; 138/0/2; p_H = 2,3×10⁻²³ |

Avaliações (H2): TA usa menos que `always` nas 4 células (140 de 140 trajetórias; p_Holm ≤ 1,1×10⁻²³).
Em comparação com `frozen`, TA usa:
- +0,8 avaliação em canais/standard (p_H = 1);
- o mesmo em canais/warm;
- +71,6 em offloading/standard (p_H = 1,8×10⁻⁸);
- +0,6 em offloading/warm (p_H = 0,36).

**Após o refinamento 1-flip comum** (`p_quality5_loc`, mesmo arquivo):

| Célula | TA | p0 | Δ (TA − p0) | p_Holm | Melhor |
|---|---|---|---|---|---|
| canais/standard | 0,6270 | 0,6601 | −0,0331 | 6×10⁻²² | **p0** |
| canais/warm | 0,6616 | 0,6834 | −0,0218 | 7×10⁻¹² | **p0** |
| offloading/standard | 0,7476 | 0,7140 | +0,0336 | 2×10⁻⁶ | TA |
| offloading/warm | 0,7992 | 0,8027 | −0,0035 | 1 | n.s. |

No refinado, TA também perde para LR-QAOA em canais/standard (0,6270 vs 0,6338; p_H = 4×10⁻⁸).

**Decisão implantada** (256 shots + refinamento, melhor amostra; `A/T/summary_pooled_confirmatory.csv`):
- O gap realizado é 0,0000% para **todas** as políticas em canais/standard e offloading/standard,
  inclusive `p0`.
- Em canais/warm fica entre 0,002% e 0,036%; em offloading/warm, entre 0,05% e 1,19%.
- O deadline esperado após o refinamento fica entre 0,666 e 0,668 em todas as políticas de
  canais/standard.

Com 8 qubits (256 estados), a métrica de decisão satura e não discrimina políticas.

### 4.4 Referências clássicas [CLÁSS] (fonte: `A/T/classical_pooled_confirmatory.csv`)

| Problema | Método | Gap médio | Dentro de 5% | Viável | Deadline | Tempo por janela |
|---|---|---|---|---|---|---|
| canais | exato (enumeração) | 0% | 1,000 | 1,000 | 0,679 | 2×10⁻⁴ s |
| canais | incumbente | 21,77% | 0,559 | 1,000 | 0,665 | <10⁻⁴ s |
| canais | incumbente + LS 1-flip | 9,98% | 0,648 | 1,000 | 0,668 | <10⁻⁴ s |
| offloading | exato | 0% | 1,000 | 0,9925 | 0,962 | 2×10⁻⁴ s |
| offloading | incumbente | 31,51% | 0,758 | 0,960 | 0,954 | <10⁻⁴ s |
| offloading | incumbente + LS 1-flip | 21,74% | 0,782 | 0,973 | 0,955 | <10⁻⁴ s |

No exato, "viável" fica abaixo de 1 no offloading porque há janelas sem estado viável: 21 de 400
janelas em S5 na VAL e 14 de 240 na DEV; nenhuma nos demais cenários (`A/T/windows.csv`). Nessas
janelas, a referência de qualidade é o conjunto de estados de menor sobrecarga, como declarado antes
do pré-registro. A enumeração exata custa ~0,2 ms por janela: **em n = 8, qualquer política QAOA é
dominada pelo solver exato** em custo e qualidade.

### 4.5 Custos (fonte: `A/T/summary_pooled_confirmatory.csv`; tempos simulados [SIM-ID], não de hardware)

Por trajetória de 20 janelas, em canais/standard:

| Política | Shots (treino + decisão) | Tempo de treino |
|---|---|---|
| `always` | 612.023 | 9,98 s |
| `ta_qaoa` | 35.699 | 0,55 s |
| `frozen` | 35.494 | 0,55 s |
| `lr_qaoa` e `p0` | 5.120 (só decisão) | 0 s |

Os demais problemas e ansätze seguem o mesmo padrão.

## 5. Respostas Q1–Q6

### Q1. Quando o `frozen` deixa de ser suficiente?

Fonte: `A/S/q1_frozen_vs_always_by_scenario.csv`. Δ rel. = (frozen − always)/always; "IC inf" é o
limite inferior relativo do IC95%; n = 20 trajetórias por cenário; Holm aplicado entre cenários.

| Cenário | canais/std Δ (IC inf) | canais/warm Δ (IC inf) | offl./std Δ (IC inf) | offl./warm Δ (IC inf) |
|---|---|---|---|---|
| S0 suave | −0,8% (−3,2%) | −0,7% (−2,1%) | +0,3% (−4,5%) | −0,05% (−0,9%) |
| S1 moderada | −4,8% (**−11,0%**) | −0,8% (−2,0%) | −1,8% (−9,5%) | −0,7% (−2,5%) |
| S2 intensa | −1,3% (−5,0%) | −5,3% (**−14,8%**) | −10,9% (**−31,1%**) | +1,5% (−0,6%) |
| S3 interferência | −3,0% (−5,5%) | −1,5% (−3,7%) | +1,5% (**−19,2%**) | +0,05% (−1,7%) |
| S4 indisponibilidade | −0,9% (−2,5%) | −0,9% (−3,1%) | −14,3% (**−27,9%**) | −0,8% (−2,4%) |
| S5 demanda | −1,1% (−3,1%) | −2,0% (−4,2%) | −4,2% (**−10,6%**) | −0,5% (−1,4%) |
| S6 capacidade | −1,2% (−3,6%) | −1,9% (−3,7%) | −4,3% (**−15,1%**) | −2,0% (−3,9%) |

Em negrito: o IC ultrapassa a margem de 10%.

- **Significância:** nenhuma diferença frozen vs always é significativa após Holm em nenhum cenário.
  O menor p_Holm é 0,095 (canais/standard S3).
- **Warm-start:** o `frozen` permanece dentro da margem de 10% em todos os cenários de offloading e
  em 6 de 7 cenários de canais. A exceção é S2, com IC até −14,8%.
- **Ansatz standard:** o `frozen` deixa de ser **demonstravelmente** suficiente (IC além de −10%) em:
  - offloading, sob mobilidade intensa (S2) e todos os eventos (S3–S6);
  - canais S1.

  Nenhuma dessas perdas é estatisticamente significativa. Com n = 20 e p_q5 absoluto de 0,03 a 0,09,
  os ICs são largos; o resultado é **inconclusivo**, não uma demonstração de perda.
- **Nível de par** (perda de reuso realizada; `A/S/q1_frozen_from_w0_loss_bins.csv`, parâmetros
  treinados na janela 0):
  - canais: a perda média chega no máximo a 4,6% (decil operational [4,53; 6,37] dB);
  - offloading: chega a 15,2%, IC [2,7%; 30,6%], no decil superior de D_frob desde a janela 0
    ([1,16; 29,8]).

### Q2. A deriva do QUBO é um indicador adequado?

**Não, na prática.** Fonte: `A/S/q2_indicator_association.csv`, Spearman com IC por bootstrap de
clusters de trajetória.

- **DEV (agrupado nos dois ansätze):** todas as correlações ficaram ≤ 0,08. O indicador do C2, D_frob,
  teve ρ = 0,011 em canais e 0,057 no offloading.
- **VAL — indicadores escolhidos:**
  - canais, `operational`: ρ = 0,062, IC [0,043; 0,080];
  - offloading, `degradation`: ρ = 0,067, IC [0,033; 0,098].

  A H5 é satisfeita formalmente (IC > 0), mas ρ < 0,07 explica uma fração desprezível da ordenação da
  perda.
- **VAL — D_frob:** ρ = 0,048 [0,026; 0,070] em canais e 0,058 [0,030; 0,081] no offloading.
- **Valores extremos:**
  - maior ρ por ansatz: canais/standard `frob_scaled`, 0,116 [0,077; 0,144];
  - canais/warm `frob`: −0,018 [−0,044; 0,005], sem associação.
- **Desacoplamento entre deriva e perda.** Em canais, a deriva acumulada é grande. As medianas de
  D_frob desde a janela 0 (`A/T/drift_by_scenario_median.csv`, VAL) são:

  | Cenário | S0 | S1 | S2 | S3 |
  |---|---|---|---|---|
  | D_frob desde a janela 0 | 0,60 | 1,68 | 4,78 | 6,02 |

  Mesmo assim, a perda média de reuso fica em no máximo 2,5% em todo decil de qualquer indicador
  (`A/S/q6_loss_by_intensity_bins.csv`). Os ângulos do QAOA p = 2 transferem bem entre esses QUBOs, e
  a magnitude da deriva quase não informa a perda.
- **Nível de política.** As 7 variantes `ta_<indicador>` são indistinguíveis entre si em canais e no
  offloading/warm. No offloading/standard, a variante escolhida na DEV (`degradation`) foi **pior** que
  `ta_operational` na VAL: Δ = −0,0018, p_Holm = 0,0018. A regra de escolha do indicador por Spearman
  na DEV não selecionou a melhor variante (`A/S/tests_ta_vs_policies_pooled.csv`).

### Q3. A política adaptativa preserva a qualidade com menos avaliações?

**Preserva, mas não por adaptar.**

- TA-QAOA é não inferior a `always` nas 4 células, com redução de avaliações de 92,0% a 95,0%
  (seção 4.1). H1 e H2 são satisfeitas.
- O TA quase não atualiza (seção 4.2) e é estatisticamente indistinguível de `frozen` (seção 4.3).
  A qualidade é preservada porque **reusar os ângulos já basta** nesses cenários.
- `periodic5` e `drift20pct` ficam mais perto de `always` (Δ entre −2,6% e +0,03%), ao custo de 1,3 a 6,2
  vezes as avaliações do TA.
- `partial` supera `always` em 3 de 4 células gastando de 2,6 a 4,2 vezes as avaliações do TA.

### Q4. TA-QAOA vs LR-QAOA?

- **Ansatz standard:** TA supera LR-QAOA em p_quality5 nos dois problemas (seção 4.3):
  - canais: +0,0050, 114/3/23, p_Holm = 2×10⁻¹⁴;
  - offloading: +0,0032, 92/1/47, p_Holm = 7,8×10⁻⁴.

  O LR-QAOA não é não inferior a `always` no offloading/standard (−11,0%).
- **Warm-start:** não há diferença significativa (p_Holm = 1 e 0,15). O LR-QAOA fica a 0,6% a 1,1% de
  `always`.
- **Custo:** o LR-QAOA não gasta avaliações por trajetória, apenas a calibração única de 4032
  avaliações por ansatz e problema. O TA gasta de 118 a 190 avaliações por trajetória.
- **Após o refinamento** em canais/standard, o LR-QAOA supera o TA (0,6338 vs 0,6270).
- **Conclusão:** com warm-start, o LR-QAOA sem treino é uma alternativa equivalente e mais barata.

### Q5. Canais vs offloading

**Canais.**
- O QUBO deriva de forma contínua com a mobilidade. A mediana do D(t) consecutivo vai de 0,024 (S0)
  a 0,121 (S1) e 0,189 (S2); a variação operacional, de 0,09 a 0,39 e 0,69 dB por janela.
- A perda de reuso é pequena em todos os cenários.
- Os limiares calibrados ficaram no extremo da distribuição (τ ≈ 14 dB) ou em ∞, e o TA degenera em
  `frozen`.

**Offloading.**
- O QUBO é dominado pela penalidade de capacidade, e a mobilidade quase não o altera: D(t)
  consecutivo ≤ 5×10⁻⁴ e D_frob desde a janela 0 ≤ 0,011 em S0–S5.
- Só eventos de capacidade (S6: 0,41) e de entrada/saída (S7: 0,85) mudam muito o QUBO.
- Os eventos de S4–S6 alteram células ocupadas e opções, e o indicador `degradation` os detecta nas
  janelas exatas.
- A perda do `frozen` no ansatz standard tem ICs que cruzam a margem, sem significância.

**Nos dois problemas.** A escolha do ansatz pesa muito mais que a política de retreino. Com warm-start,
p_q5(always) é 0,4238 contra 0,0983 em canais e 0,5285 contra 0,0527 no offloading. Além disso, o
warm-start torna o reuso robusto: as perdas de `frozen` ficam em no máximo ~2% em todo o offloading e em 6 de 7
cenários de canais.

### Q6. A partir de que intensidade de mudança o retreino importa?

Fonte: `A/S/q6_loss_by_intensity_bins.csv`; pares da VAL, decis, ambos os ansätze; perda relativa a
M_a.

- **Canais:** a perda média de reuso **nunca chega a 5%** em nenhum decil de nenhum indicador; o
  máximo é 2,5%. A perda passa a ser detectável (IC > 0) a partir de:
  - variação operacional ≥ 0,45 dB: 1,2%, IC [0,5%; 1,8%];
  - D_frob ≥ 0,15: 1,2%, IC [0,3%; 2,0%].

  Mobilidade de até 30 m/s e os eventos testados **não** exigem retreino com margem de 10%.
- **Offloading:** a perda chega a ≥ 5% para D_frob ∈ [0,42; 0,96] (6,4%, IC [1,7%; 11,7%]) e a ≥ 10%
  para D_frob ≥ 0,96 (12,3%, IC [5,4%; 20,3%]). No indicador `degradation`, fica em 10,4%
  [3,9%; 17,5%] acima de 0,38, contra 1,0% abaixo. Por variação operacional, a relação não é monótona.
- **Mobilidade (H4):** a perda do `frozen` não cresce de forma monótona de S0 a S2 em canais
  (Q1: −0,8%, −4,8%, −1,3% no standard), e nenhuma diferença é significativa. **H4 não é sustentada**
  para mobilidade.
- **Resposta:** na faixa testada, o retreino só importa, com margem de 10%, para **mudanças
  estruturais do QUBO de offloading** (D_frob ≳ 0,5–1, isto é, eventos de capacidade, topologia ou
  disponibilidade que mudam as células ocupadas). Para mobilidade e eventos radioelétricos de canais,
  não importa.

### S7 — entrada e saída de enlaces/tarefas (exploratório; `A/T/summary_S7_exploratory.csv`, `A/S/tests_S7_exploratory.csv`)

**Canais/standard.** É o único caso em que o mecanismo adaptativo foi exercido com efeito: o
indicador `operational` registra a entrada de enlaces (−30 dB → ativo).
- Decisões: 34 FULL (22 além da janela 0) e 12 PARTIAL em 240.
- Qualidade: p_q5 de 0,1276 (TA), contra 0,1274 (`always`) e 0,1244 (`frozen`).
- TA − frozen = +0,0032, IC [0,0011; 0,0056], p_Holm = 0,032, com 355,8 avaliações contra 2368,5 de
  `always`.
- É exploratório, com n = 12.

**Demais células.** O TA coincide com o `frozen` (warm) ou fica próximo dele. No offloading/standard,
TA − always = −0,0053, IC [−0,0129; 0,0014], não significativo.

## 6. Resultados negativos e implicação para a C2

**Resultados negativos** (todos [SIM-ID], n = 8, p = 2):

1. **A adaptação não trouxe benefício sobre congelar os parâmetros em S0–S6.** TA vs `frozen` tem
   p_Holm = 1 nas 4 células. O mecanismo só fez diferença no S7 exploratório (canais/standard).
2. **O indicador D_frob do C2 e todos os candidatos associam-se apenas fracamente à perda de reuso**
   (ρ ≤ 0,12 agrupado; ≤ 0,14 por cenário na VAL).
3. **Os limiares calibrados degeneraram:** τ = ∞ em canais/warm, τ ≈ 14 dB (quase o máximo) em
   canais/standard e τ2 = ∞ em offloading/warm. O motivo é que a perda isotônica raramente chega a
   5% ou 10%.
4. **A regra de escolha do indicador na DEV não escolheu a melhor variante na VAL** em
   offloading/standard.
5. **Retreinar do zero a cada janela (`always`, 120 avaliações) não é o teto de qualidade:** o
   `partial` o supera em 3 de 4 células.
6. **Em n = 8, o QAOA não é competitivo com o solver exato:** 0,2 ms por janela, gap 0. Após o
   refinamento, o QAOA treinado perde para o controle `p0` (distribuição uniforme ou estado de
   warm-start) em canais.
7. **H4 (perda crescente com a mobilidade) não foi sustentada.**

**Ajuste sugerido para a C2.** Não alegar que a adaptação temporal guiada por deriva preserva a
qualidade "por adaptar". Os dados sustentam reformular a contribuição como:

- **reuso de parâmetros** treinados uma vez, não inferior ao retreino por janela (margem 10%), com
  cerca de 95% menos avaliações, em mobilidade de até 30 m/s e nos eventos S3–S6;
- **gatilho por indicador como salvaguarda e detector de eventos estruturais.** No offloading, o
  indicador `degradation` dispara exatamente nas janelas de evento; não há ganho significativo de
  qualidade em n = 8;
- **ajuste fino curto e contínuo** (`partial`, 20 avaliações por janela) como primitiva de adaptação
  melhor que retreinar do zero;
- **warm-start como a escolha que mais pesa na qualidade.**

Para sustentar um benefício da adaptação seria preciso um regime em que o reuso perca de fato:
n maior, em que p_quality5 e a decisão não saturem, ruído [SIM-R] ou hardware, ou eventos estruturais
mais fortes (perfil `extended`). Esses resultados ainda não existem.

## 7. Desvios e problemas conhecidos

**Do pré-registro até a execução do `standard`: nenhum desvio de código, protocolo ou análise.** O
SHA-256 de todos os `.py` usados na execução é igual ao registrado. A única mudança posterior, uma correção de robustez,
está descrita abaixo. Os únicos passos executados após o congelamento foram:
- a reexecução de `test_exp01.py`;
- a reexecução de duas tarefas para checar o determinismo;
- a extração de tabelas para este relatório, feita com scripts temporários fora da pasta que só leem
  os CSV/JSON produzidos.

**Correção posterior à execução (2026-12-14), autorizada pelo usuário: robustez de `exp01_analysis.py`.**

- **Problema:** `onset()` quebrava com `KeyError 'problem'` ao receber uma lista vazia de bins. Isso sempre acontece com o conjunto DEV de uma execução só-VAL com calibração congelada, que é o caso do perfil `extended` do HPC-01. O defeito foi encontrado no teste do pacote HPC (verificação HPC-01E).
- **Correção:** guarda `if not bins: return out` logo após `out = {}`.
- **Hashes:** o SHA-256 do arquivo passa de `d84b9cdc…`, o hash do pré-registro, para `de25bdb0…`. Nenhum outro arquivo mudou.
- **Verificação:** a análise `standard` foi reexecutada com o código corrigido, a partir das 472 tarefas, numa pasta separada. Os resultados publicados não mudam:
  - calibração com o mesmo SHA-256;
  - 19 CSV byte-idênticos, inclusive `decision_log.csv`, conferido com o `.sha256` versionado;
  - 2 JSON de estatística e 11 PNG byte-idênticos;
  - 11 PDF diferentes só na data de criação embutida;
  - 11 SVG diferentes só na data e nos identificadores aleatórios do matplotlib.
- **Manifesto:** o `manifest.json` do `standard` continua com o hash do código que o produziu.

**Antes do pré-registro** (declarado em `smoke_declaration.json`, incorporado ao pré-registro; apenas
sementes DEV):

1. **Falha da tentativa 1 do smoke.** Uma janela de offloading sem estado viável quebrava
   `evaluate_distribution`. Foi introduzido `qmask`: a referência de qualidade passa a ser o conjunto
   de estados viáveis ou, se não houver nenhum, o de menor sobrecarga de capacidade. `p_feasible`
   continua estrito.
2. **Correções só de análise e figuras** depois do smoke 2: mapeamento de papel do conjunto smoke,
   posição de legendas e F5 como diferença pareada.
3. **Aumento do perfil standard** (12 trajetórias DEV e 20 VAL por cenário), apenas por tempo de
   execução observado. As constantes do offloading **não** foram ajustadas, embora o QUBO tenha se
   mostrado pouco sensível à mobilidade.

**Problemas conhecidos:**

- **QUBO de offloading dominado pela penalidade.** A mobilidade quase não muda Q (seção 5, Q5).
  Mantido por regra (sem ajuste pós-hoc).
- **Desenho em malha aberta,** como no C2: a decisão do QAOA não realimenta o estado operacional.
  Isso mantém o pareamento, mas não mede efeitos de fechamento de malha.
- **Cache de FULL por (janela, ansatz), compartilhado entre políticas** (números aleatórios comuns).
  Aumenta o poder pareado; as diferenças entre políticas vêm só das decisões de quando atualizar.
- **Custo da calibração não incluído por trajetória:** a calibração LR (4032 avaliações por ansatz e
  problema) e a da DEV para o TA ficam fora das contagens de avaliações por trajetória.
- **Janelas sem estado viável:** 21 de 400 (S5, VAL) e 14 de 240 (S5, DEV) no offloading. No smoke,
  isso aparecera em S6.
- **`test_exp01.py` importa `effectiveness_study/campaign.py`,** que cria `effectiveness_study/results/`
  se não existir (está em `DEPENDS.txt`). O caminho de execução HPC não importa esse módulo.
- **Volume dos resultados:** `results/standard/` ocupa 194 MB:
  - `tasks/`: 128 MB, 472 JSON;
  - `A/T/decision_log.csv`: 57 MB.

  Cabe ao agente principal decidir o que versionar.
- **Arquivo fora da pasta:** `git status` mostra `article_sbrc2027/main.pdf` modificado. **Não** foi
  alterado por este experimento, que escreveu apenas em `exp01_temporal/`.

## 8. Limitações

- Apenas [SIM-ID]: sem ruído de dispositivo, sem transpilação e sem hardware. Os tempos são de
  simulação.
- n = 8 (6 a 8 no S7), p = 2, um orçamento FULL (120 avaliações, COBYLA, 3 partidas) e um PARTIAL
  (20). Nesse tamanho, as métricas de decisão saturam e o solver exato é trivial.
- A margem relativa de 10% é generosa quando p_quality5 é pequeno. Em canais/standard, equivale a
  0,0098 absoluto.
- A perda de par é normalizada por M_a da DEV. Os decis agrupam os dois ansätze, cujos níveis de
  p_q5 diferem muito.
- O ICs por cenário usam n = 20, e as análises por cenário são secundárias. O S7 tem n = 12 e é
  exploratório.
- Os cenários S5 e S6 de canais são análogos de tráfego e potência, não de computação; os parâmetros
  físicos estão justificados no pré-registro, mas não foram calibrados com traços reais.
- O perfil `extended` (novas sementes, variantes de intensidade S1h–S6x) está implementado e
  pré-registrado, mas **não foi executado** aqui (destino: HPC).
  - `list_tasks` gera 1120 tarefas, sem sobreposição de sementes com o standard.
  - A análise sem estágio DEV, que é o caso do extended, não foi exercitada localmente.

## 9. Figuras (`A/figures/`, cada uma em PDF, PNG e SVG)

| Figura | Conteúdo |
|---|---|
| F1_drift_over_time | D(t) consecutivo por cenário, mediana e IQR, VAL |
| F2_decisions_channels, F2_decisions_offloading | fração de trajetórias por ação do TA-QAOA, por janela |
| F3_quality_over_windows_channels, F3_quality_over_windows_offloading | p_quality5 por janela (always, frozen, ta_qaoa, lr_qaoa) |
| F4_evaluations | avaliações por trajetória, com IC95% |
| F5_quality_cost_frontier | diferença pareada relativa a `always` vs avaliações, com a margem de 10% |
| F6_smooth_vs_intense_mobility | S0/S1/S2: deriva e perda do `frozen` |
| F7_abrupt_events | S3–S6: p_quality5 em torno das janelas 7 e 14 |
| F8_indicator_association | Spearman indicador × perda de reuso (DEV e VAL) |
| F9_loss_vs_operational_intensity | perda de reuso por decil de intensidade operacional |

## 10. Arquivos produzidos (todos em `exp01_temporal/`)

**Código:**
- `exp01_scenarios.py`, `exp01_core.py`, `exp01_analysis.py`;
- `hpc_module.py` (EXPERIMENT_ID = 'HPC-01'; `list_tasks`, `run_task`, `calibrate`, `analyze`);
- `profiles.py` (smoke, standard, extended);
- `run_local.py`, `prereg.py`, `test_exp01.py`, `DEPENDS.txt`.

**Pré-registro:**
- `preregistration.json` (congelado em 2026-12-14T13:16:26Z);
- `smoke_declaration.json`.

**Calibração:** `calibration/standard.json`, entrada congelada do perfil `extended`, idêntica a
`results/standard/calibration.json`.

**Resultados:**
- `results/standard/`: `tasks/*.json` (472), `calibration.json`, `manifest.json` e `analysis/`, com
  `tables/` (10 CSV), `statistics/` (9 CSV + `calibration_used.json`), `figures/` (33 arquivos) e
  `summary.json`;
- `results/smoke/`, `results/smoke_attempt1_discarded/`.

**Logs:** `logs/standard_run.log`, `logs/standard_start.txt`, `logs/standard_end.txt`,
`logs/smoke_run2.log`, `logs/smoke_analyze.log`, `logs/smoke_attempt1_discarded.log`.

## 11. Comandos (a partir da raiz do repositório `drone_qaoa_exp/`)

```bash
PY="C:/Users/diego/Desktop/PROJETOS DE DESENVOLVIMENTO/Drones/.venv_qiskit/Scripts/python.exe"
export PYTHONIOENCODING=utf-8 RAYON_NUM_THREADS=1
"$PY" exp01_temporal/test_exp01.py                                      # consistência (3 testes)
"$PY" exp01_temporal/run_local.py --profile smoke --workers 4           # smoke (sementes DEV)
"$PY" exp01_temporal/prereg.py                                          # congela preregistration.json
"$PY" exp01_temporal/run_local.py --profile standard --workers 4        # DEV -> calibração -> VAL -> análise
"$PY" exp01_temporal/run_local.py --profile standard --workers 4 --stage analyze   # só reanálise (retoma tarefas existentes)
# HPC: perfil 'extended' (somente VAL, calibração congelada calibration/standard.json)
"$PY" exp01_temporal/run_local.py --profile extended --workers 4
```

O `run_local.py` grava um JSON atômico por tarefa e retoma tarefas já completas. Ele recusa
sobrescrever uma calibração com SHA diferente e exige o pré-registro nos perfis standard e extended.
