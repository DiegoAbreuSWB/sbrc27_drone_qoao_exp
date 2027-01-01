# Tabelas geradas de `results/smoke/analysis` (report_tables.py)

Instâncias: 3 (2 estendidas, 1 C1). Referência: {'optimum': 3, 'best_known': 0}. MILP ótimo em 3, CP-SAT ótimo em 3; tempo máximo do MILP 0,036 s; ótimos restritos não provados: 0.

## Tempo dos solvers exatos por tamanho (instâncias estendidas)

| n | instâncias | MILP mediana (s) | MILP máx (s) | CP-SAT mediana (s) | CP-SAT máx (s) | MILP ótimo | opções/tarefa |
|---|---|---|---|---|---|---|---|
| 8 | 1 | 0,017 | 0,017 | 0,018 | 0,018 | 1/1 | 12,1 |
| 16 | 1 | 0,034 | 0,034 | 0,054 | 0,054 | 1/1 | 13,9 |

## Gap médio [IC95%] por método (% do ótimo; `ref_type` em instances.csv)

| método | all-ext | all-c1 | n=8 ext | n=16 ext |
|---|---|---|---|---|
| Incumbente A0 (guloso chegada) | 316,55 [0,00; 633,11] | 66,18 [66,18; 66,18] | 0,00 [0,00; 0,00] | 633,11 [633,11; 633,11] |
| Guloso PA (início do LNS) | 13,36 [1,32; 25,40] | 24,64 [24,64; 24,64] | 1,32 [1,32; 1,32] | 25,40 [25,40; 25,40] |
| SA | 0,51 [0,00; 1,01] | 5,96 [5,96; 5,96] | 0,00 [0,00; 0,00] | 1,01 [1,01; 1,01] |
| Multistart LS | 12,70 [0,00; 25,40] | 24,64 [24,64; 24,64] | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| GRASP | 0,00 [0,00; 0,00] | 23,67 [23,67; 23,67] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] |
| Amostragem uniforme global | 239,27 [6,09; 472,45] | 682,37 [682,37; 682,37] | 6,09 [6,09; 6,09] | 472,45 [472,45; 472,45] |
| CP-SAT | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] |
| LNS exato, base ×2 | 12,70 [0,00; 25,40] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| LNS exato, D* ×2 | 12,70 [0,00; 25,40] | 18,20 [18,20; 18,20] | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| LNS argmin QUBO 2-local, D* | 13,36 [1,32; 25,40] | 18,20 [18,20; 18,20] | 1,32 [1,32; 1,32] | 25,40 [25,40; 25,40] |
| TA-QAOA LR bruto (D*) | 12,70 [0,00; 25,40] | 17,71 [17,71; 17,71] | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| TA-QAOA LR + ref. (D*) | 12,70 [0,00; 25,40] | 18,20 [18,20; 18,20] | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| QAOA padrão bruto (D*) | 12,70 [0,00; 25,40] | 23,35 [23,35; 23,35] | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| QAOA padrão + ref. | 12,70 [0,00; 25,40] | 18,20 [18,20; 18,20] | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| QAOA warm bruto (D*) | 13,36 [1,32; 25,40] | 21,90 [21,90; 21,90] | 1,32 [1,32; 1,32] | 25,40 [25,40; 25,40] |
| QAOA warm + ref. | 13,36 [1,32; 25,40] | 20,37 [20,37; 20,37] | 1,32 [1,32; 1,32] | 25,40 [25,40; 25,40] |
| Uniforme bruto (D*) | 13,36 [1,32; 25,40] | 24,64 [24,64; 24,64] | 1,32 [1,32; 1,32] | 25,40 [25,40; 25,40] |
| Uniforme + ref. (D*) | 12,70 [0,00; 25,40] | 18,20 [18,20; 18,20] | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| LR bruto, repr. exata | 12,70 [0,00; 25,40] | 21,10 [21,10; 21,10] | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| LR + ref., repr. exata | 12,70 [0,00; 25,40] | 18,20 [18,20; 18,20] | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| TA-QAOA LR bruto (base) | 13,10 [0,80; 25,40] | 17,71 [17,71; 17,71] | 0,80 [0,80; 0,80] | 25,40 [25,40; 25,40] |
| TA-QAOA LR + ref. (base) | 12,70 [0,00; 25,40] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |

## Tempo de parede mediano (s) por método e tamanho (estendidas)

| método | n=8 ext | n=16 ext |
|---|---|---|
| MILP | 0,017 | 0,034 |
| CP-SAT | 0,018 | 0,054 |
| SA | 0,353 | 0,703 |
| LNS exato D* | 0,026 | 0,065 |
| TA-QAOA LR + ref. (simulado) | 0,560 | 1,392 |
| QAOA padrão + ref. (simulado) | 2,554 | 6,119 |
| QAOA warm + ref. (simulado) | 3,822 | 5,353 |

## Perda de seleção de alternativas: ótimo restrito conjunto (gap %, média) [CLÁSS]

| grupo | instâncias | lp_pa_k2 | lp_pa_k3 | cost_pa_k3 | lp_pa_k4 | lp_pa_k6 |
|---|---|---|---|---|---|---|
| c1 | 1 | 1,13 | 0,00 | 22,38 | 0,00 | 0,00 |
| full ρ=1.0 | 2 | 12,70 | 12,70 | 12,70 | 0,00 | 0,00 |

## LNS com oráculo exato: gap médio [IC95%] por decomposição [CLÁSS]

| variante | estendidas | C1 | blocos/execução (ext) |
|---|---|---|---|
| Q8 base x2 | 13,36 [1,32; 25,40] | 24,64 [24,64; 24,64] | 6,0 |
| Q8 ovl x2 | 13,36 [1,32; 25,40] | 24,64 [24,64; 24,64] | 10,0 |
| Q16 base x2 | 12,70 [0,00; 25,40] | 0,00 [0,00; 0,00] | 3,0 |
| Q16 base x4 | 12,70 [0,00; 25,40] | 0,00 [0,00; 0,00] | 6,0 |
| Q16 cd x2 | 12,70 [0,00; 25,40] | 24,64 [24,64; 24,64] | 3,0 |
| Q16 cd x4 | 12,70 [0,00; 25,40] | 24,64 [24,64; 24,64] | 6,0 |
| Q16 dual x2 | 12,70 [0,00; 25,40] | 16,59 [16,59; 16,59] | 3,0 |
| Q16 lpsel x2 | 12,70 [0,00; 25,40] | 16,59 [16,59; 16,59] | 3,0 |
| Q16 ovl x2 | 12,70 [0,00; 25,40] | 18,20 [18,20; 18,20] | 4,0 |
| Q16 ovl x4 | 12,70 [0,00; 25,40] | 18,20 [18,20; 18,20] | 8,0 |
| Q24 base x2 | 12,70 [0,00; 25,40] | 18,20 [18,20; 18,20] | 3,0 |
| Q24 ovl x2 | 12,70 [0,00; 25,40] | 18,20 [18,20; 18,20] | 3,0 |

## Decomposição da perda (p.p. do ótimo; média [IC95%]) — cadeia F* → R_sel → LNS exato → argmin 2-local → QAOA bruto → QAOA + ref.

| D | grupo | inst. | gap do início (PA) | seleção | decomposição | representação | algoritmo (LR) | ruído | refinamento | gap final |
|---|---|---|---|---|---|---|---|---|---|---|
| dstar | all-c1 | 1 | 24,64 [24,64; 24,64] | 0,00 [0,00; 0,00] | 18,20 [18,20; 18,20] | 0,00 [0,00; 0,00] | -0,48 [-0,48; -0,48] | não avaliado | 0,48 [0,48; 0,48] | 18,20 [18,20; 18,20] |
| dstar | all-ext | 2 | 13,36 [1,32; 25,40] | 12,70 [0,00; 25,40] | 0,00 [0,00; 0,00] | 0,66 [0,00; 1,32] | -0,66 [-1,32; 0,00] | não avaliado | 0,00 [0,00; 0,00] | 12,70 [0,00; 25,40] |
| dstar | level=full | 2 | 13,36 [1,32; 25,40] | 12,70 [0,00; 25,40] | 0,00 [0,00; 0,00] | 0,66 [0,00; 1,32] | -0,66 [-1,32; 0,00] | não avaliado | 0,00 [0,00; 0,00] | 12,70 [0,00; 25,40] |
| dstar | n=8 ext | 1 | 1,32 [1,32; 1,32] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | 1,32 [1,32; 1,32] | -1,32 [-1,32; -1,32] | não avaliado | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] |
| dstar | n=16 ext | 1 | 25,40 [25,40; 25,40] | 25,40 [25,40; 25,40] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | não avaliado | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| dstar | full rho=1.0 | 2 | 13,36 [1,32; 25,40] | 12,70 [0,00; 25,40] | 0,00 [0,00; 0,00] | 0,66 [0,00; 1,32] | -0,66 [-1,32; 0,00] | não avaliado | 0,00 [0,00; 0,00] | 12,70 [0,00; 25,40] |
| base | all-c1 | 1 | 24,64 [24,64; 24,64] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | 17,71 [17,71; 17,71] | não avaliado | -17,71 [-17,71; -17,71] | 0,00 [0,00; 0,00] |
| base | all-ext | 2 | 13,36 [1,32; 25,40] | 12,70 [0,00; 25,40] | 0,00 [0,00; 0,00] | 0,66 [0,00; 1,32] | -0,26 [-0,52; 0,00] | não avaliado | -0,40 [-0,80; 0,00] | 12,70 [0,00; 25,40] |
| base | level=full | 2 | 13,36 [1,32; 25,40] | 12,70 [0,00; 25,40] | 0,00 [0,00; 0,00] | 0,66 [0,00; 1,32] | -0,26 [-0,52; 0,00] | não avaliado | -0,40 [-0,80; 0,00] | 12,70 [0,00; 25,40] |
| base | n=8 ext | 1 | 1,32 [1,32; 1,32] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | 1,32 [1,32; 1,32] | -0,52 [-0,52; -0,52] | não avaliado | -0,80 [-0,80; -0,80] | 0,00 [0,00; 0,00] |
| base | n=16 ext | 1 | 25,40 [25,40; 25,40] | 25,40 [25,40; 25,40] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | não avaliado | 0,00 [0,00; 0,00] | 25,40 [25,40; 25,40] |
| base | full rho=1.0 | 2 | 13,36 [1,32; 25,40] | 12,70 [0,00; 25,40] | 0,00 [0,00; 0,00] | 0,66 [0,00; 1,32] | -0,26 [-0,52; 0,00] | não avaliado | -0,40 [-0,80; 0,00] | 12,70 [0,00; 25,40] |

Perda de algoritmo para outros resolvedores de bloco (D*, p.p.; média):

| grupo | LR | padrão | warm | uniforme | LR na repr. exata (vs LNS exato) |
|---|---|---|---|---|---|
| all-ext | -0,66 | -0,66 | 0,00 | 0,00 | 0,00 |
| all-c1 | -0,48 | 5,15 | 3,70 | 6,44 | 2,90 |

## Testes pré-registrados (Wilcoxon pareado bicaudal, Holm na família primária)

| comparação (a − b) | n | dif. média (p.p.) [IC95%] | a<b / empates / a>b | p | p Holm |
|---|---|---|---|---|---|
| H1 decomposition: D* vs base (exact oracle), ext | 2 | 0,00 [0,00; 0,00] | 0/2/0 | 1 | 1 |
| H1b equal block budget: D* x2 vs base x4 (exact oracle), ext | 2 | 0,00 [0,00; 0,00] | 0/2/0 | 1 | 1 |
| H2 representation: 2-local argmin vs exact oracle (D*), ext | 2 | 0,66 [0,00; 1,32] | 0/1/1 | 1 | 1 |
| H3 algorithm: LR-QAOA raw vs 2-local argmin (D*), ext | 2 | -0,66 [-1,32; 0,00] | 1/1/0 | 1 | 1 |
| H3 algorithm: LR-QAOA raw vs uniform raw (D*), ext | 2 | -0,66 [-1,32; 0,00] | 1/1/0 | 1 | 1 |
| H3 algorithm: LR-QAOA+ref vs uniform+ref (D*), ext | 2 | 0,00 [0,00; 0,00] | 0/2/0 | 1 | 1 |
| H3 algorithm: standard QAOA raw vs LR raw (D*), ext | 2 | 0,00 [0,00; 0,00] | 0/2/0 | 1 | 1 |
| H3 algorithm: warm-start QAOA raw vs LR raw (D*), ext | 2 | 0,66 [0,00; 1,32] | 0/1/1 | 1 | 1 |
| H4 hybrid vs classical: TA-QAOA (LR+ref, D*) vs SA, ext | 2 | 12,19 [0,00; 24,39] | 0/1/1 | 1 | 1 |
| H4 hybrid vs classical: TA-QAOA (LR+ref, D*) vs PA greedy, ext | 2 | -0,66 [-1,32; 0,00] | 1/1/0 | 1 | 1 |
| H4 hybrid vs classical: TA-QAOA (LR+ref, D*) vs exact-oracle LNS (D*), ext | 2 | 0,00 [0,00; 0,00] | 0/2/0 | 1 | 1 |

## Testes exploratórios e de sensibilidade (Holm dentro da família exploratória; sensibilidade sem correção)

| comparação | n | dif. média | a<b/emp./a>b | p | p Holm |
|---|---|---|---|---|---|
| D* vs base (exact) [level=full] | 2 | 0,00 | 0/2/0 | 1 | 1,000 |
| TA-QAOA vs SA [level=full] | 2 | 12,19 | 0/1/1 | 1 | 1,000 |
| LR raw vs uniform raw [level=full] | 2 | -0,66 | 1/1/0 | 1 | 1,000 |
| argmin2l vs exact [level=full] | 2 | 0,66 | 0/1/1 | 1 | 1,000 |
| D* vs base (exact) [full rho=1.0] | 2 | 0,00 | 0/2/0 | 1 | 1,000 |
| TA-QAOA vs SA [full rho=1.0] | 2 | 12,19 | 0/1/1 | 1 | 1,000 |
| LR raw vs uniform raw [full rho=1.0] | 2 | -0,66 | 1/1/0 | 1 | 1,000 |
| argmin2l vs exact [full rho=1.0] | 2 | 0,66 | 0/1/1 | 1 | 1,000 |

## Tendências (Spearman, exploratório)

| tendência | n | ρ_s | p |
|---|---|---|---|

## QAOA nos blocos: probabilidade no ótimo do bloco e custo de treino (média por execução, estendidas, D*) [SIM-ID]

| resolvedor | p(ótimo do bloco) | p uniforme | blocos | shots | avaliações de circuito de treino | shots de treino |
|---|---|---|---|---|---|---|
| LR-QAOA (all-ext) | 0,0012 | 0,00002 | 4,0 | 1024 | 0 | 0 |
| LR-QAOA (all-c1) | 0,0003 | 0,00002 | 6,0 | 1536 | 0 | 0 |
| LR-QAOA repr. exata (all-ext) | 0,0013 | 0,00002 | 4,0 | 1024 | 0 | 0 |
| LR-QAOA repr. exata (all-c1) | 0,0003 | 0,00002 | 6,0 | 1536 | 0 | 0 |
| QAOA padrão (all-ext) | – | – | 4,0 | 1024 | 48 | 12288 |
| QAOA padrão (all-c1) | – | – | 6,0 | 1536 | 72 | 18432 |
| QAOA warm (all-ext) | – | – | 4,0 | 1024 | 48 | 12288 |
| QAOA warm (all-c1) | – | – | 6,0 | 1536 | 72 | 18432 |
| uniforme (all-ext) | – | – | 4,0 | 1024 | 0 | 0 |
| uniforme (all-c1) | – | – | 6,0 | 1536 | 0 | 0 |

## Recursos lógicos por bloco de Q = 16 qubits (dois primeiros blocos completos da passada 0, D*)

| grupo | blocos | qubits | termos 2-corpos (QUBO 2-local) | CX lógicos/camada (2-local) | termos Z (repr. exata) | CX lógicos/camada (exata) | peso máx. (exata) | fração de escolhas viáveis |
|---|---|---|---|---|---|---|---|---|
| c1 | 1 | 16,0 | 65,0 | 130,0 | 63493 | 884084 | 16,0 | 0,0024 |
| full | 2 | 16,0 | 44,0 | 88,0 | 65494 | 916920 | 16,0 | 0,0144 |

## Métricas de rede (médias por instância, estendidas)

| método | servidas | descartadas | violações de prazo | latência média (s) | energia UAV (J) | utiliz. borda | utiliz. enlace |
|---|---|---|---|---|---|---|---|
| MILP (ótimo) | 12,0 | 0,00 | 1,00 | 1,023 | 4,88 | 0,311 | 0,322 |
| TA-QAOA LR + ref. | 11,5 | 0,50 | 1,50 | 0,952 | 4,83 | 0,231 | 0,236 |
| SA | 12,0 | 0,00 | 1,00 | 1,016 | 4,88 | 0,271 | 0,301 |
| Guloso PA | 11,5 | 0,50 | 1,50 | 0,936 | 5,10 | 0,231 | 0,277 |
| Incumbente A0 | 11,0 | 1,00 | 2,50 | 0,978 | 4,56 | 0,291 | 0,301 |
