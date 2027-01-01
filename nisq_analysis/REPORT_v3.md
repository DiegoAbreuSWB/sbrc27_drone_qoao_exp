# NISQ v3: escala com redes de SWAP verdadeiras, modelo de ruído e C3 (compilação ciente de calibração)

Rótulos:
- [COMP]: só compilação;
- [SIM-R]: simulação de matriz densidade com ruído de snapshot;
- [PROJ]: projeção;
- [HW]: dados de hardware.

Nada aqui foi executado em hardware novo. Pré-registro: `results/v3/preregistration.json`, escrito às 2026-12-13T23:02Z, antes das execuções completas.

## 1. Escala com redes de SWAP verdadeiras (`resource_scaling_v3.py`) [COMP]/[PROJ]

Canais em grafo completo, de 8 a 64 enlaces, snapshot S5.

**Alvo v3.** Elementos inoperantes são removidos do Target.
- R2b: Sabre de nível 3 nesse alvo.
- R5: rede ímpar–par construída porta a porta numa linha escolhida por `rank_lines`.
- R6: R5 com RZZ fracionário nas posições só-ZZ.

| enlaces, p | R5 (rede) 2q | R2b (Sabre) 2q | log10 ESP R5 | log10 ESP R2b | melhor linha CZ |
|---|---|---|---|---|---|
| 32, p=1 | 1.487 | 2.529 | −2,22 | −3,75 | — |
| 32, p=2 | 2.974 | 5.190 | −4,20 | −7,31 | — |
| 48, p=1 | 3.383 | 5.763 | −5,65 | −8,11 | — |
| 48, p=2 | 6.766 | 12.048 | −10,88 | −19,96 | — |
| 64, p=1 | 6.047 | 10.428 | −10,86 | −17,01 | −9,73 |
| 64, p=2 | 12.094 | 21.204 | −20,83 | −42,87 | −18,89 |

- **H_S1 (rede > Sabre em n ≥ 32): ACEITA** em todos os tamanhos ≥ 32. O mesmo vale no trecho n ≥ 32 de H_C3d.
- **R6 ≈ R5** (1–2 portas a menos). Em K_n, quase toda posição é ZZ+SWAP, que custa 3 CZ com ou sem RZZ nativo.
- **H_S2 (rede fracionária ingênua < CZ em n = 64): NÃO TESTADA.** A variante ingênua não foi executada em v3; só a variante "merged".
- **H_S3 (família esparsa de offloading) e varredura de poda: NÃO EXECUTADAS.** Desvio declarado.
- **Projeção λ = 0,1** (erros 10× menores), 64/p2: 10^−2,07 na linha da regra e 10^−1,89 na melhor linha.
- **Aceitação T03-e.** A contagem 6.047 portas a 64/p1 reproduz o diagnóstico do auditor. O log10 ESP (−10,86) difere de −18,32 porque a linha é outra: escolhida por `rank_lines` no alvo v3, não a `good_line` v2.
- **Autocorreção.** Uma versão anterior do artigo e de `RESEARCH_PROGRESS.md` comparava R5 com o R2 da tabela v2 (dispositivo completo, 9.681 portas, −31,3). Essa comparação misturava alvos e foi substituída por R2b.

## 2. Modelo de ruído ajustado (T09; `noise_calibration.py`, `results/v3/noise_fit.json`) [SIM-R]+[HW]

- Fatores ajustados nas instâncias DEV da R1: s2 = 2,75 (erro de 2 qubits), s1 = 0,63, sro = 0,76, sT = 2,86, com ociosidade.
- Fora da amostra, o erro absoluto de p_quality5 cai de 0,047 (S5 cru) para 0,017 (Holm p = 0,012); Spearman = 0,97.
- **O critério pré-registrado FALHOU:** o viés no offloading é +0,010, com IC [0,0005; 0,021] que exclui 0.
- Consequência pré-registrada: o mundo primário de C3 é o snapshot cru, e o seletor de E2 é o de máximo ESP (seção 4).

## 3. C3 offline (`transpilation_study_v3.py` + `analyze_c3.py`) [COMP]+[SIM-R]

**Pool.** 80 circuitos com p ≥ 1 × 3 janelas (S5, S3, S1) × 48 candidatos = 11.520 compilações.
- Todas têm TV sem ruído < 1e-5 (máx. 7,4e-6); 0 erros; 0 usos de elemento inoperante.
- ≈11 candidatos simulados por pool: todas as escolhas de seletor, S0, o padrão do Qiskit e 6 aleatórios.

**Desvios declarados:**
- D1: divisão de instâncias pré-registrada, em vez da alfabética do código;
- D2: pesos MO por regret mínimo;
- D3: 1/5/5/10 sementes em vez de 20; "melhor do pool" = melhor simulado;
- D4: mundo ajustado só no S5.

### Resultados no mundo do snapshot cru (primário), instâncias TEST (n = 10)

| Seletor (S5) | TV | regret | p_quality5 | melhor do pool | regret ≤ 0,005 |
|---|---|---|---|---|---|
| S0 executado (prefixo q0–q7) | 0,151 | 0,089 | 0,191 | 0% | 0% |
| padrão Qiskit (o3, semente 0) | 0,075 | 0,013 | 0,217 | 0% | 35% |
| **máximo ESP** | **0,062** | **0,0003** | **0,222** | **77,5%** | **100%** |
| ESP com ociosidade | 0,069 | 0,007 | 0,219 | 35% | 55% |
| mínimo de portas 2q | 0,066 | 0,004 | 0,221 | 52,5% | 72,5% |
| mínima profundidade 2q | 0,075 | 0,013 | 0,219 | 27,5% | 42,5% |
| mínima duração | 0,069 | 0,007 | 0,220 | 32,5% | 52,5% |
| MO (pré-registrado = código) | 0,062 | 0,0003 | 0,222 | 77,5% | 100% |
| regra E2: ESP só-CZ (secundária) | 0,076 | 0,013 | 0,226 | 2,5% | 25% (1 faltante) |

*Autocorreção:* a primeira versão desta tabela misturava, nas duas últimas colunas, valores da amostra DEV+TEST (por exemplo, 80% para o ESP). Todos os valores agora vêm de TEST, de `c3_selector_summary.csv`.

Testes da família pré-registrada (Holm dentro de cada janela, TEST):
- **H_C3a (ESP < S0 em TV): ACEITA nas três janelas.**
  - S5: −0,089 [−0,108; −0,069]; S3: −0,102; S1: −0,108.
  - 10/10 instâncias e Holm p = 0,008 em cada janela.
- **ESP < padrão Qiskit:** −0,0125 (S5), −0,0139 (S3), −0,0130 (S1); 10/10; Holm 0,008.
- **H_C3b (MO não melhor que ESP): ACEITA.**
  - Os dois ajustes, o do código (Spearman) e o pré-registrado (regret mínimo), convergiram para peso 1 em −log ESP.
  - O MO coincide com o ESP em todos os circuitos.
- **H_C3c (ESP com ociosidade ≤ ESP em regret): REJEITADA no mundo cru.**
  - Regret +0,0067 (S5, Holm 0,031) e +0,0093 (S3, Holm 0,016); S1: +0,012, Holm 0,063.
  - Ressalva: o mundo cru não simula decoerência ociosa. A comparação justa é o mundo ajustado (seção 3.1).
- **H_C3e (Spearman(−log ESP, TV) > Spearman(2q, TV) dentro do pool): ACEITA.**
  - S5: 0,90 contra 0,78 (9/10, p = 0,004); S3: 0,93 contra 0,86; S1: 0,90 contra 0,77.
- **H_C3d (estrutura): ACEITA no offloading.**
  - O melhor do pool é roteado/ciente de ruído em 100% dos circuitos de offloading nas três janelas.
  - Nos canais (n = 6), roteado vence em 83% (S5), 53% (S3) e 88% (S1); nos demais, vence a rede de SWAP (CZ ou fracionária).
  - Para n ≥ 32, ver seção 1.
- **Família dos vencedores.** O ESP escolhe `frac_o3` (nível 3 com RZZ fracionário nativo) em todos os 80 circuitos em S5 e em S1. Em S3 são 62/80: 16 de canais vão para `swapnet_frac_merged` e 2 de offloading para `preset_o2`.

### Calibração defasada (exploratório)

A escolha ESP é feita com S1 ou S3 e avaliada sob o ruído S5, contra a escolha feita com o próprio S5 (20 instâncias):
- S1 → S5: TV +0,0054 [0,0036; 0,0072], 20/20; p_quality5 −0,0027, 19/20.
- S3 → S5: TV +0,0079 [0,0066; 0,0093], 20/20; p_quality5 −0,0033, 20/20.

O efeito é pequeno, mas sistemático, e não monotônico com a idade da calibração.

### 3.1 Mundo ajustado (S5, com ociosidade) e regra só-CZ de E2

**Mundo ajustado** (D4: S5, parâmetros de `noise_fit.json`, com decoerência ociosa)
- Inclui todos os candidatos simulados no mundo cru e todas as escolhas de seletor; 9 recompilações não reprodutíveis foram excluídas.
- Instâncias TEST:

| Seletor | TV | regret | p_quality5 | melhor do pool |
|---|---|---|---|---|
| S0 executado | 0,271 | 0,153 | 0,156 | 0% |
| padrão Qiskit | 0,153 | 0,036 | 0,186 | 2,5% (1 valor faltante) |
| máximo ESP (= MO) | 0,135 | 0,016 | 0,199 | 32,5% |
| ESP com ociosidade | 0,126 | 0,007 | 0,203 | 52,5% |
| mínima duração | 0,119 | 0,001 | 0,205 | 80% |
| regra E2 (ESP só-CZ) | 0,150 | 0,031 | 0,185 | 0% (1 valor faltante) |

- H_C3a ESP < S0: −0,137 [−0,168; −0,104], 10/10, Holm 0,008.
- ESP < padrão Qiskit: −0,018, 10/10, Holm 0,008.
- **H_C3c no mundo ajustado: direção a favor da ociosidade** (regret −0,009; 6 vitórias, 1 derrota; Holm 0,063, n.s.). O sinal se inverte em relação ao mundo cru, que não simula ociosidade.
- O critério de mínima duração, não pré-registrado como primário, é o melhor neste mundo. Isso indica que, se a decoerência ociosa for real na escala ajustada (sT = 2,86), a duração importa mais que a contagem de portas. É a principal pergunta para o hardware (E2).

**Regra congelada de E2** (ESP sem portas fracionárias; família secundária, não pré-registrada; TEST)
- Contra S0: −0,075 (S5), −0,091 (S3), −0,095 (S1); 10/10; Holm 0,006. No mundo ajustado: −0,121, 10/10.
- **Contra o padrão do Qiskit: empate.** +0,0013 (S5, n.s.); −0,0035 (S3, 8/10, Holm 0,11); −0,0006 (S1, n.s.). No mundo ajustado: −0,003, n.s.
- Contra o ESP com portas fracionárias: pior por +0,014 (S5, 10/10, Holm 0,006) e por +0,015 no mundo ajustado (9/10, Holm 0,020).
- Na amostra completa DEV+TEST (n = 20; exploratório), a regra E2 fica marginalmente melhor que o padrão em S3 (−0,0038; 17/20; p = 0,004) e no mundo ajustado (−0,0076; 15/20; p = 0,015). Em S1 e S5 não há diferença. Mesmo onde existe, a diferença é pequena perante a vantagem fracionária (+0,011 a +0,018).
- Valores faltantes da regra E2 no mundo cru (escolhas sem simulação reprodutível): 4 em S5, 5 em S3 e 6 em S1, num total de 15 (ver `c3_nonreproducible.csv`).
- **Leitura.** A vantagem do C3 sobre o padrão do Qiskit vem das portas RZZ fracionárias. A regra congelada para E2 deve empatar com o braço S_RT (preset nível 3 no alvo do dia) e superar com folga o S0. Esta é a predição registrada para E2, antes de qualquer execução.

## 4. Seletor congelado para E2

- `results/v3/frozen_selector.json`: `sel_esp`, sem portas fracionárias.
- Hashes de `c3_select.py`, `transpilation_study_v3.py`, `swapnet.py`, `common.py` e `transpilation_study.py`.
- Congelado às 2026-12-14T03:01:31Z (commit a22cf1e às 03:01:41Z), com a fase 1 em 87/240 e sem nenhum CSV de seleção. O estudo terminou às 03:40:51Z (`manifest_transpilation_v3.json`).
- A regra veio do pré-registro (T09 falhou → só ranking de ESP), não dos resultados.
- A exclusão de RZZ fracionário foi uma escolha de desenho de E2: mesmo modo de portas da R1 para todos os braços, inclusive DD/twirling.
- **Consequência que só os resultados mostraram:** o ESP offline escolhe quase sempre `frac_o3`. A regra de E2 opera, portanto, num pool diferente do vencedor offline. A seção 3.1 avalia offline exatamente a regra de E2.
- **Teste de aceitação de `c3_select.py`** (`logs/c3_select_offline_check.log`): com `RAYON_NUM_THREADS=1`, a mesma regra no S5 reproduziu a escolha do estudo em 12/12 circuitos amostrados (pubs 2, 15, …, 114).
- Mudar o seletor depois de ver os resultados seria uma decisão pós-hoc e não foi feita. Um braço E2 adicional com portas fracionárias é uma decisão do usuário (custo de QPU e compatibilidade com DD/twirling a verificar).

## 5. Reprodutibilidade da recompilação

A análise recompila cada candidato que simula e compara contagem 2q e log ESP com os valores do estudo.

**Divergências encontradas** (mesma contagem 2q, log ESP diferente em 4e-5 a 4e-3; presets de nível 1, 2 e 3 e `frac_o3`):
- 7 de 859 recompilações do mundo ajustado;
- 15 de 179 das escolhas da regra só-CZ.

**Diagnóstico** (`logs/rayon_determinism.txt`), com o mesmo candidato compilado em 5 processos novos:
- com threads padrão, saíram duas variantes de layout (qubits 143/144 trocados), mesmo com `PYTHONHASHSEED` fixo;
- com `RAYON_NUM_THREADS=1`, as 5 execuções foram idênticas e iguais ao valor do estudo.

Isso é consistente com desempate não determinístico nos passes Rust multi-thread do Qiskit 2.4.2. A evidência vem de um único candidato.

**Medidas:**
- As linhas divergentes são excluídas da análise e listadas em `results/v3/c3_nonreproducible.csv`, com a origem. O número de valores ausentes por seletor aparece em `c3_selector_summary.csv` (coluna `missing_sim`).
- `analyze_c3.py`, `ibm_campaign/e1_e2.py` e o executor do HPC fixam `RAYON_NUM_THREADS=1`.
- O estudo original rodou multi-thread. Por isso a reexecução no HPC pode diferir em alguns candidatos, e isso deve ser comparado com `local_reference`.
- Para E2, o circuito escolhido no dia é registrado em `c3_choices.json`.
