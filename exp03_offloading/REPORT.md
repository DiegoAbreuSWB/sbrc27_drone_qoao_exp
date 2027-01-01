# EXP-03 — Offloading de tarefas com restrições mais representativas

- **Data:** 2026-12-14.
- **Pasta:** `exp03_offloading/`.
- **Contrato HPC:** `HPC-02`.
- **Pré-registro:** `preregistration.json`, congelado em 2026-12-14T13:17:02Z, antes de qualquer instância EVAL do perfil `standard`.

> **Procedência deste texto.** O agente que executou o EXP-03 redigiu este relatório, mas o harness o impediu de gravar o arquivo. A sessão principal conferiu os números centrais contra os arquivos de resultado e gravou o texto com autorização do usuário, em 2026-12-14. Foram conferidos:
> - `summary.json`;
> - `instances.csv`;
> - `summary_by_regime.csv`;
> - `loss_decomposition_summary.csv`;
> - `tests_primary.json`;
> - `trends.json`;
> - `report_tables.md`.
>
> A única alteração no texto do agente foi no Resumo: ele agora explicita que o IC bootstrap da diferença TA-QAOA − SA exclui zero, como já constava na §3.3.

**Rótulos.**
- [CLÁSS]: solvers clássicos, oráculo exato de bloco e otimizador ideal do QUBO 2-local.
- [SIM-ID]: QAOA em statevector ideal (LR, padrão, warm-start) e amostragem uniforme, usados como resolvedores de bloco.
- [SIM-R]: **não usado** (ruído não avaliado).
- Nenhum resultado usa hardware IBM.

Todos os números vêm de arquivos gerados pelo código desta pasta.
- Fonte padrão: `results/standard/analysis/tables/` (CSV) e `statistics/` (JSON).
- Todas as tabelas, inclusive as não reproduzidas aqui, estão em `results/standard/analysis/tables/report_tables.md`, gerado por `report_tables.py`.
- Gap = 100·(custo − F*)/F*.

## Resumo
- **[CLÁSS] Solvers exatos.** MILP (HiGHS) e CP-SAT provaram o ótimo nas 150 instâncias EVAL (120 estendidas + 30 C1). Tempos (`summary.json`, `instances.csv`):
  - MILP: máximo de 2,865 s; mediana em n = 64 de 0,354 s;
  - CP-SAT: máximo de 1,517 s.

  Nas escalas avaliadas (n ≤ 64), as restrições mais ricas **não** tornam o problema difícil para solvers exatos.
- **Gap médio nas estendidas (IC95 %):**

  | método | gap médio (%) |
  |---|---|
  | TA-QAOA LR+ref (D* = ovl) [SIM-ID] | 10,56 [7,50; 13,93] |
  | SA [CLÁSS] | 7,11 [5,02; 9,35] |
  | LNS com oráculo exato D* [CLÁSS] | 10,78 |
  | guloso PA [CLÁSS] | 28,85 |

- **TA-QAOA vs SA.** O SA é melhor na média: diferença +3,45 p.p., IC95 % [0,89; 6,32]. O teste de postos pré-registrado, porém, não é significativo (Holm p = 0,59; 40/39/41).
- **TA-QAOA vs LNS exato.** O TA-QAOA empata com o LNS de oráculo exato: −0,23 p.p., com 113/120 empates.
- **LR-QAOA vs amostragem uniforme.** Após o refinamento, a LR-QAOA não difere da amostragem uniforme (−0,43 p.p., Holm p = 0,27). Pela regra pré-registrada, o ganho é atribuído à amostragem + refinamento clássico, não ao QAOA.
- **Decomposição melhorada (D* = ovl).** Reduz a perda de decomposição de forma significativa nas estendidas:
  - −1,95 p.p., Holm p = 4,7e-5;
  - com orçamento igual de blocos: −1,73, Holm p = 0,0028.

  Isso equivale a 20,4 % da perda da partição base. No C1 a redução não é significativa. A decomposição continua sendo o principal gargalo do pipeline.

## 1. Desenho experimental
### 1.1 Modelo
Cada tarefa escolhe uma opção (destino, início): UAV local, uma das 2 bordas (MEC) mais próximas, nuvem ou descarte.

**Recursos.** Cada opção ocupa células de recurso com demanda inteira:
- núcleos de borda × slot;
- canais UAV→borda × slot;
- uplink celular × slot;
- CPU do UAV × slot;
- bateria do UAV, em cJ.

A solução é viável se nenhuma célula excede a capacidade.

**Custo.** Custo = prioridade × (conclusão − liberação) + 20 × prioridade × atraso + 2 × energia_J + taxas.
- O prazo é suave: até 2 slots de atraso, penalizados.
- O descarte tem custo maior que qualquer opção servida.

**Janela.** 16 slots de 0,25 s.

### 1.2 Gerador (`gen.py`) e níveis
Parâmetros e justificativas operacionais: `preregistration.json → generator.parameters`.

| nível | conteúdo |
|---|---|
| `c1` (controle) | instâncias C1/SBRC originais (demanda unitária, capacidade 1, sem descarte), adaptadas sem mudar custos nem células; LP, ótimo MILP, gulosos e candidatos `lp_pa` verificados idênticos ao C1 (`tests/test_exp03.py`) |
| `het` | cargas lognormais (mediana 0,8 Gciclos), demanda de núcleos q ∈ {1,2,3} maleável, bordas heterogêneas (2–3 GHz/núcleo), classes crítica/normal/background (25/50/25 %, prioridades 9/3/1) com prazos distintos, descarte |
| `comm` | `het` + dados (lognormal, mediana 2 Mbit), enlaces UAV→borda limitados em canais (2 MHz, SNR 30 dB a 100 m, expoente 2,5) e uplink celular (5 Mbit/s; 25 % do volume a ρ = 1) |
| `energy` | `comm` + bateria por UAV (50 % da energia para executar localmente todas as suas tarefas) |
| `full` | `energy` + capacidade variável no tempo (núcleos e canais, senoide ±35 % + ruído) |

- **Contenção:** ρ = demanda nominal / capacidade, com núcleos e canais escalados. O ρ realizado está em `instances.csv`.
- **Frota:** UAVs = ⌈n/8⌉; bordas = ⌈n/16⌉.
- **Desenho pareado:** a mesma semente gera as mesmas tarefas em todos os níveis e contenções.

### 1.3 Tamanhos, tarefas e qubits
- **Tamanhos:** n ∈ {8, 16, 32, 64}.
- **Alternativas:** k = 3 por tarefa (`lp_pa`: âncora PA + 2 opções de maior massa LP).
- **Qubits:** a codificação domain-wall usa 2 qubits por tarefa, logo **um bloco de Q = 16 qubits = 8 tarefas**. O QUBO conjunto exigiria 2n qubits (128 em n = 64). Também foram testados Q = 8 e Q = 24, com oráculo exato.
- **Perfil `standard`:**
  - het/comm/energy com ρ = 1; full com ρ ∈ {0,6; 1,0; 1,5}; 5 sementes → 120 instâncias estendidas;
  - 30 instâncias C1: em n = 16 e 32, as 20 instâncias EVAL do C1; em n = 8 e 64, 5 cada;
  - total: 150 instâncias, 300 tarefas.

### 1.4 Algoritmos
- **Exatos [CLÁSS]:** MILP HiGHS (60 s, com bound dual) e CP-SAT (1 worker, 30 s).
- **Heurísticas [CLÁSS]:**
  - gulosos por chegada (incumbente A0), priority-aware (PA, início do LNS), EDF e custo;
  - SA (1000·n avaliações), multistart LS e GRASP;
  - amostragem uniforme global (1000·n).
- **TA-QAOA:** LP → `lp_pa` com k = 3 → QUBO 2-local por bloco (Q = 16) → LNS (2 passadas, D*) com resolvedor QAOA. Só aceita solução de bloco viável e estritamente melhor.
- **Resolvedores de bloco:**
  - exato [CLÁSS];
  - argmin2l: o argmin ideal do QUBO 2-local, aceito só se viável de fato [CLÁSS];
  - LR-QAOA (p = 4, δ = 1,0, 256 shots) [SIM-ID];
  - QAOA padrão (p = 2, COBYLA, 40 avaliações × 256 shots) [SIM-ID];
  - warm-start (ε = 0,1) [SIM-ID];
  - uniforme (p = 0) [SIM-ID].

  Cada um roda bruto e com refinamento C1 (reparo + descida de 1 movimento, sempre clássico). A LR-QAOA também roda na representação exata (PUBO de alta ordem).
- **Decomposições [CLÁSS]:**
  - `base`: partição C1;
  - `dual`: acoplamento pelos duais da LP;
  - `lpsel`: discordância com a LP;
  - `ovl`: janelas sobrepostas, com passo de meio bloco, ao longo de uma cadeia de acoplamento dual;
  - `cd`: dirigida por conflito (arrependimento + BFS pelos bloqueadores).

  Cada uma foi testada com 2 e 4 passadas.

### 1.5 Referência e cadeia de perdas
F* = ótimo provado (MILP ou CP-SAT). Em todas as 150 instâncias, `ref_type = optimum`.

Componentes, em p.p. de F*:

| componente | definição |
|---|---|
| seleção | R_sel − F*, com R_sel = ótimo restrito com `lp_pa` e k = 3 |
| decomposição | LNS exato(D) − R_sel |
| representação | LNS argmin2l(D) − LNS exato(D) |
| algoritmo | LNS QAOA bruto(D) − LNS argmin2l(D) |
| ruído | não avaliado |
| refinamento | LNS QAOA+ref(D) − LNS QAOA bruto(D) |

Execuções da mesma decomposição compartilham a partição.

**Estatística:**
- unidade = instância;
- IC95 % por bootstrap (10 000 reamostras);
- Wilcoxon pareado bicaudal;
- Holm por família.

## 2. Pré-registro, calibração e desvios
1. **Exploração declarada.**
   - Foram vistas no desenho sementes ad hoc (nunca EVAL) e 6 instâncias C1 EVAL: `c1_n16_s9101600–02` e `c1_n32_s9103200–02`. Há teste de sensibilidade sem elas.
   - Smoke e probe de tempo usaram apenas sementes DEV.
2. **Bug de semeadura, corrigido antes do congelamento.**
   - A partição dependia do rótulo do método, e resolvedores diferentes viam partições diferentes.
   - A calibração v0 escolhia D* = `cd`; a v1 corrigida escolhe **D* = `ovl`**.
   - Gap DEV por decomposição (`results/dev_calibration.json`):

     | base | dual | lpsel | ovl | cd |
     |---|---|---|---|---|
     | 11,20 | 11,54 | 11,58 | 9,52 | 9,93 |

   - A v0 está em `results/dev_calibration_v0_label_seeding.json`.
   - Como `ovl` usa mais blocos, foi pré-registrado o H1b (orçamento igual de blocos).
   - δ(LR) = 1,0 nas duas calibrações.
3. **Alterações após o congelamento.**
   - `analysis.py`: apenas o layout dos rótulos da fig3 (SHA c6c6246c… → edadeb53…). A reanálise produziu tabelas e estatísticas byte-idênticas.
   - `report_tables.py`: arquivo novo; só formata tabelas e inclui uma seção explicitamente pós-hoc.
   - Demais códigos inalterados. Os 300 JSON de tarefa trazem os hashes congelados.
4. **Limitações de instância.** Em n = 8 a contenção é grosseira (arredondamento inteiro), e um único bloco cobre a instância, de modo que a perda de decomposição é 0.
5. **Ruído não avaliado.** A simulação de densidade com 16 qubits ficou fora do orçamento, e os blocos do C1 estavam saturados por amostragem.
6. **Tempos.** O tempo do QAOA é de simulação em CPU, não de QPU.
7. **Amostragem uniforme global.** Não houve nenhuma amostra viável em 70 de 150 instâncias: 35/35 em n = 64, 33/35 em n = 32 e 2 em n = 16. As médias dessa linha são condicionais.
8. **`run_summary.json`.** Foi sobrescrito pela reanálise (wall_s = 10,6 s). O tempo real da execução está em `logs/run_standard.log`.

## 3. Resultados
### 3.1 Gap e tempo por tamanho (estendidas) — `summary_by_regime.csv`
| método | n=8 | n=16 | n=32 | n=64 | todas |
|---|---|---|---|---|---|
| MILP / CP-SAT [CLÁSS] | 0 | 0 | 0 | 0 | 0 |
| SA [CLÁSS] | 1,30 | 3,53 | 14,21 | 9,39 | 7,11 |
| Guloso PA [CLÁSS] | 41,26 | 16,88 | 33,12 | 24,14 | 28,85 |
| LNS exato base ×2 [CLÁSS] | 0,82 | 4,62 | 25,63 | 19,85 | 12,73 |
| LNS exato D* ×2 [CLÁSS] | 0,82 | 4,61 | 23,65 | 14,05 | 10,78 |
| TA-QAOA LR bruto [SIM-ID] | 1,41 | 4,83 | 24,01 | 15,40 | 11,41 |
| TA-QAOA LR + ref. [SIM-ID] | 0,82 | 4,49 | 22,83 | 14,09 | 10,56 |
| QAOA padrão + ref. [SIM-ID] | 0,82 | 4,49 | 23,65 | 14,04 | 10,75 |
| Uniforme + ref. [SIM-ID] | 0,82 | 5,16 | 23,85 | 14,11 | 10,98 |

Tempo mediano em n = 64 (os QAOA são simulados):

| MILP | CP-SAT | SA | LNS exato D* | LR+ref | padrão+ref | warm+ref |
|---|---|---|---|---|---|---|
| 0,354 s | 0,583 s | 5,29 s | 0,50 s | 9,62 s | 109,4 s | 107,1 s |

No C1, o TA-QAOA tem gap de 13,17 [8,97; 17,93], contra 13,69 [10,06; 18,56] do SA.

### 3.2 Decomposição da perda (D* = ovl; p.p.; média [IC95 %]) — `loss_decomposition_summary.csv`
| grupo | inst. | seleção | decomposição | representação | algoritmo (LR) | ruído | refinamento | final |
|---|---|---|---|---|---|---|---|---|
| estendidas | 120 | 3,19 [2,01; 4,50] | 7,59 [4,89; 10,68] | 10,67 [4,94; 17,43] | −10,04 [−17,10; −4,22] | n.a. | −0,86 [−2,54; 1,26] | 10,56 [7,50; 13,93] |
| C1 | 30 | 0,62 [0,25; 1,08] | 12,58 [8,32; 17,39] | 0,00 | 4,22 [1,76; 7,11] | n.a. | −4,26 [−7,13; −1,79] | 13,17 [8,97; 17,93] |
| het | 20 | 0,10 | 0,55 | 1,11 | 0,25 | n.a. | −1,51 | 0,51 |
| comm | 20 | 2,83 | 5,92 | 0,31 | −3,13 | n.a. | 2,85 | 8,77 |
| energy | 20 | 4,91 | 16,18 | 17,30 | −18,53 | n.a. | 1,23 | 21,09 |
| full | 60 | 3,78 | 7,63 | 15,11 | −12,95 | n.a. | −2,57 | 10,99 |
| n = 8 | 30 | 0,82 | 0,00 | 34,40 | −33,81 | n.a. | −0,59 | 0,82 |
| n = 16 | 30 | 1,80 | 2,81 | 4,43 | −4,20 | n.a. | −0,35 | 4,49 |
| n = 32 | 30 | 6,77 | 16,88 | 2,74 | −2,38 | n.a. | −1,19 | 22,83 |
| n = 64 | 30 | 3,39 | 10,66 | 1,13 | 0,22 | n.a. | −1,31 | 14,09 |
| full ρ = 0,6 | 20 | 1,53 | 3,73 | 18,97 | −18,20 | n.a. | −2,26 | 3,76 |
| full ρ = 1,0 | 20 | 3,48 | 7,93 | 13,56 | −11,34 | n.a. | −2,22 | 11,41 |
| full ρ = 1,5 | 20 | 6,32 | 11,22 | 12,79 | −9,30 | n.a. | −3,23 | 17,80 |

**Leitura honesta.**

**Representação e algoritmo devem ser lidos juntos.**
- A "perda de representação" pré-definida mede um otimizador **ideal** do QUBO 2-local. O argmin dele é inviável nas restrições reais em 16–28 % dos blocos estendidos e em 0 % no C1 (análise pós-hoc em `report_tables.md`).
- O QAOA e a amostragem uniforme verificam cada amostra na energia real e por isso escapam de boa parte dessa perda. É isso que torna negativo o componente "algoritmo".
- O efeito líquido representação + algoritmo (LR bruto − LNS exato) é, pós-hoc, +0,63 [−1,45; 2,22] p.p. nas estendidas e +4,22 [1,76; 7,11] no C1.
- Após o refinamento, LR+ref − LNS exato ≈ 0 em todos os grupos.

**Gargalo.**
- O gargalo do pipeline é a **decomposição**: 7,59 p.p. nas estendidas e 12,58 no C1. Ela cresce com n (Spearman ρ = 0,718, p = 2,8e-20).
- Em seguida vem a **seleção de alternativas**, que cresce com a riqueza das restrições (ρ = 0,261, p = 0,019) e com a contenção (ρ = 0,264, p = 0,042).
- Com k = 6, a perda de seleção cai para no máximo 2,44. Candidatos escolhidos só pelo custo (`cost_pa` com k = 3) perdem até 25,97 (C1).
- A orientação pela LP, que é clássica, é decisiva.

**Refinamento.** Pode sair positivo (comm, energy) por dependência de trajetória: o LNS com refinamento aceita outra solução de bloco mais cedo e segue outro caminho. Os ICs incluem 0.

### 3.3 Testes pré-registrados (Wilcoxon pareado, Holm na família primária) — `tests_primary.json`
| comparação (a − b) | n | dif. média [IC95 %] | a<b/emp./a>b | p Holm |
|---|---|---|---|---|
| H1 D* vs base (exato), ext | 120 | −1,95 [−4,21; 0,41] | 47/62/11 | 4,7e-5 |
| H1 D* vs base (exato), C1 | 30 | −2,74 [−6,81; 0,87] | 14/9/7 | 0,72 |
| H1b D* ×2 vs base ×4 (orçamento igual), ext | 120 | −1,73 [−4,00; 0,64] | 39/67/14 | 0,0028 |
| H2 argmin2l vs exato (D*), ext | 120 | +10,67 [4,94; 17,43] | 3/72/45 | 1,7e-7 |
| H3 LR bruto vs argmin2l, ext | 120 | −10,04 [−17,10; −4,22] | 36/37/47 | 1 |
| H3 LR bruto vs uniforme bruto, ext | 120 | −14,38 [−20,17; −9,39] | 87/32/1 | 4,6e-15 |
| H3 LR+ref vs uniforme+ref, ext | 120 | −0,43 [−1,07; −0,03] | 7/111/2 | 0,27 |
| H3 padrão bruto vs LR bruto, ext | 120 | +3,31 [0,82; 6,22] | 25/52/43 | 0,081 |
| H3 warm bruto vs LR bruto, ext | 120 | +4,02 [1,68; 6,85] | 40/40/40 | 0,59 |
| H4 TA-QAOA vs SA, ext | 120 | +3,45 [0,89; 6,32] | 40/39/41 | 0,59 |
| H4 TA-QAOA vs guloso PA, ext | 120 | −18,30 [−25,47; −12,15] | 99/21/0 | 7,4e-17 |
| H4 TA-QAOA vs LNS exato (D*), ext | 120 | −0,23 [−0,81; 0,11] | 3/113/4 | 1 |
| H4 TA-QAOA vs SA, C1 | 30 | −0,52 [−7,34; 5,75] | 19/1/10 | 1 |

**Sensibilidade** (C1 sem as 6 instâncias exploradas, sem correção):
- H1: −0,80 (9/8/7, p = 0,71);
- H4: +0,45 (14/1/9, p = 0,99).

**Teste de postos × IC bootstrap.** Em dois casos os dois discordam:
- H1: o teste de postos é significativo, mas o IC bootstrap da média cruza 0 (cauda pesada);
- H4 vs SA: ocorre o oposto. O IC da média exclui 0, mas não há predominância em frequência (40/41).

**Regras de decisão.**

| hipótese | critério | resultado |
|---|---|---|
| "LNS melhorado reduz o gargalo" | — | **satisfeita** nas estendidas, também com orçamento igual; **não** no C1 |
| "QAOA agrega valor" | LR < uniforme bruto **e** com refinamento, ambos com Holm < 0,05 | **não satisfeita**; os ganhos são atribuídos à amostragem + refinamento clássico |
| "Híbrido competitivo" | não significativamente pior que o SA no teste de postos | satisfeita em todos os regimes; o SA é melhor na média, e os solvers exatos permanecem a referência e resolvem tudo de forma ótima |

### 3.4 Decomposições do LNS (oráculo exato; gap médio) [CLÁSS]
| variante | estendidas | C1 | blocos/execução (ext) |
|---|---|---|---|
| Q16 base ×2 | 12,73 | 15,94 | 7,5 |
| Q16 dual ×2 | 13,33 | 16,41 | 7,5 |
| Q16 lpsel ×2 | 12,80 | 15,84 | 7,5 |
| Q16 ovl ×2 (D*) | 10,78 | 13,20 | 13,0 |
| Q16 cd ×2 | 10,17 | 8,20 | 7,5 |
| Q16 base ×4 | 12,51 | 12,61 | 15,0 |
| Q16 ovl ×4 | 9,50 | 11,34 | 26,0 |
| Q16 cd ×4 | 9,85 | 7,68 | 15,0 |
| Q8 base ×2 / ovl ×2 | 14,88 / 13,65 | 27,27 / 26,44 | 15 / 28 |
| Q24 base ×2 / ovl ×2 | 12,11 / 8,39 | 10,80 / 9,32 | 6 / 9 |

- **Redução da perda de decomposição (estendidas):** base 9,54 → D* 7,59 p.p., ou seja, 20,4 % da perda da base.
- A melhoria é real, mas modesta: o LNS continua muito acima do ótimo restrito (R_sel: 3,19).
- **Pós-hoc, não pré-registrado:**
  - `cd` ×2 vs base ×2: −2,56 nas estendidas (p = 1,7e-6) e −6,89 no C1 sem as exploradas (p = 0,016);
  - `cd` vs `ovl` nas estendidas: −0,61 (p = 0,71).

  A calibração DEV escolheu `ovl`. A `cd` teria sido ao menos tão boa, mas isso é pós-hoc e não substitui D*.

### 3.5 Clássico vs híbrido por regime (gap médio %; TA − SA com Holm exploratório)
| regime | SA | LNS exato D* | TA-QAOA LR+ref | Uniforme+ref | TA − SA | p Holm |
|---|---|---|---|---|---|---|
| C1 | 13,69 | 13,20 | 13,17 | 15,85 | −0,52 | 1 |
| het | 0,95 | 0,66 | 0,51 | 0,71 | −0,44 | 1 |
| comm | 4,39 | 8,75 | 8,77 | 8,81 | +4,38 | 1 |
| energy | 9,89 | 21,09 | 21,09 | 21,10 | +11,20 | 1 |
| full (todos ρ) | 9,14 | 11,40 | 10,99 | 11,76 | +1,85 | 1 |
| full ρ = 0,6 | 2,11 | 5,25 | 3,76 | 5,25 | +1,65 | 1 |
| full ρ = 1,0 | 7,92 | 11,41 | 11,41 | 11,41 | +3,49 | 1 |
| full ρ = 1,5 | 17,40 | 17,54 | 17,80 | 18,62 | +0,40 | 1 |
| n = 8 | 1,30 | 0,82 | 0,82 | 0,82 | −0,48 | 1 |
| n = 16 | 3,53 | 4,61 | 4,49 | 5,16 | +0,95 | 1 |
| n = 32 | 14,21 | 23,65 | 22,83 | 23,85 | +8,61 | 1 |
| n = 64 | 9,39 | 14,05 | 14,09 | 14,11 | +4,70 | 0,713 |

**Onde o clássico continua superior:**
- Em **todos** os regimes, MILP/CP-SAT obtêm o ótimo provado em menos de 3 s.
- Entre as heurísticas, o SA é nominalmente melhor que o TA-QAOA em comm, energy, full, n = 32 e n = 64, sem significância após Holm. O poder é limitado: 20–30 instâncias por regime e 52 testes.
- Em todos os regimes, o TA-QAOA coincide com o LNS de oráculo exato e com uniforme+ref. A qualidade é determinada pelo arcabouço clássico: LP, candidatos, decomposição e refinamento.

### 3.6 Recursos, treino e métricas de rede
- **Recursos por bloco de Q = 16** (`qaoa_block_resources.csv`):
  - QUBO 2-local: 41,9–55,8 termos de 2 corpos, ou seja, 83,8–111,6 CX lógicos por camada;
  - representação exata: 60,9 mil–64,6 mil termos Z, 849 mil–902 mil CX lógicos por camada, peso máximo ≈ 16;
  - fração de escolhas viáveis por bloco: de 0,34 % (C1) a 3,1 % (het).
- **[SIM-ID] LR-QAOA:** probabilidade no ótimo do bloco de 0,0014 por shot, contra 0,00002 da amostragem uniforme (estendidas).
- **Custo de treino por execução (estendidas):**

  | resolvedor | avaliações de circuito | shots |
  |---|---|---|
  | QAOA padrão | 513 | 131 217 |
  | warm-start | 518 | 132 582 |
  | LR-QAOA | sem treino | — |

- **Métricas de rede** (médias, estendidas):

  | método | servidas | descartadas | violações de prazo | latência (s) | energia UAV (J) |
  |---|---|---|---|---|---|
  | MILP | 29,7 | 0,34 | 1,18 | 0,740 | 8,94 |
  | TA-QAOA LR+ref | 29,2 | 0,78 | 1,97 | 0,746 | 8,88 |
  | SA | 29,4 | 0,57 | 1,70 | 0,750 | 8,92 |
  | guloso PA | 28,9 | 1,08 | 2,64 | 0,776 | 9,05 |

### 3.7 Figuras (`results/standard/analysis/figures/`, PDF/PNG/SVG)
| arquivo | conteúdo |
|---|---|
| `fig1_gap_vs_size` | gap vs n por método |
| `fig2_time_vs_size` | tempo vs n (QAOA simulado) |
| `fig3_loss_decomposition` | perdas empilhadas por nível e por n |
| `fig4_contention_heterogeneity` | efeito de ρ e do nível de restrições |
| `fig5_lns_decomposition` | decomposições base vs melhoradas |

## 4. Limitações
- Ruído não avaliado.
- QAOA apenas em simulação ideal; os tempos não são de QPU.
- Escala limitada a n ≤ 64 (o perfil `extended`, com n = 128, não foi executado).
  - Nessas escalas, os solvers exatos resolvem tudo em segundos, e nenhum regime favorável ao híbrido foi encontrado.
  - As instâncias não foram construídas para dificultar os clássicos.
- A cadeia de perdas atribui a "representação" a um otimizador ideal; para resolvedores por amostragem, deve-se ler o efeito líquido.
- Contenção grosseira em n = 8.
- Testes por regime com baixo poder.
- 6 instâncias C1 EVAL vistas no desenho (há análise de sensibilidade).

## 5. Reprodução
Comandos executados em `exp03_offloading/`, com `PYTHONIOENCODING=utf-8 RAYON_NUM_THREADS=1` e o Python de `Drones/.venv_qiskit`:
```
python calibrate_dev.py --workers 4 > logs/calibrate_dev_v1.log
python run_local.py --profile smoke --workers 4 > logs/run_smoke.log
python make_prereg.py
python run_local.py --profile standard --workers 4 > logs/run_standard.log 2>&1
python run_local.py --profile standard --workers 4 --analyze-only
python report_tables.py --profile standard
```
- **Testes:** `python exp03_offloading/tests/test_exp03.py`, executado a partir da raiz do repositório; os 6 passam.
- **Tempo do perfil `standard`:** 8 704,7 s de parede (2 h 25 min; 13:17:06Z–15:42:13Z), com 4 workers. A soma dos tempos de tarefa foi de 34 686,6 s.
