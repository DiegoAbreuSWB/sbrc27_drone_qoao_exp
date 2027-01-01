# Comparação clássica forte (T05/T08): relatório

Todos os números são **[CLÁSS]**: tempos medidos nesta máquina, com um worker por solver. Fontes: `results/full/analysis/*.csv` e `summary.json`; pré-registro em `preregistration.json` (2026-12-14T01:33:00Z).

## Offloading (20 instâncias)

| Método | Gap médio vs ótimo completo | Ótimas | Tempo mediano (máx.) |
|---|---|---|---|
| MILP completo (HiGHS) | 0% | 20/20 | 0,072 s (0,130 s) |
| CP-SAT (OR-Tools, 1 worker) | 0% | 20/20 | 0,046 s (0,147 s) |
| SA 2000×3 a partir do melhor guloso | 23,0% | 0 | 0,57 s |
| Guloso priority-aware | 34,4% | 0 | 1,4 ms |
| Oráculo restrito (MILP, 2 alternativas por tarefa) | 74,0% | 0 | 7 ms |
| Pipeline QUBO por blocos (bloco exato) | 82,8% | 0 | 28 ms |
| Incumbente A0 (= guloso por chegada) | 105,1% | 0 | 1,2 ms |

- **O espaço restrito a duas alternativas por tarefa perde 74% em média.** Esse é o espaço usado pela formulação QUBO anterior. Até o bloco resolvido exatamente fica 82,8% acima do ótimo.
- **O guloso priority-aware supera o pipeline QUBO inteiro.** Diferença −48,4 p.p., IC95% [−87,8; −11,7], Holm p = 0,0029 (H2). O gargalo é a representação, não o solver; ver `representation_study`.
- **O MILP completo resolve todas as instâncias em menos de 0,15 s.** No modelo atual, com capacidade unitária, não há regime em que um solver quântico seja necessário para o offloading.

## Canais

Conjuntos analisados:
- **static108:** 6, 8 e 12 enlaces;
- **temporal:** 8 enlaces, 400 janelas de 2 s;
- **scale84:** até 64 enlaces, com limite de 10 s para os solvers exatos.

| Conjunto | Resultado |
|---|---|
| static108, 12 enlaces | Enumeração exata em 1,6 ms. GW-SDP + local ótimo em 36/36, em 0,19 s. CP-SAT ótimo em 0,115 s. |
| temporal, 8 enlaces | Exato em 0,05 ms por janela. Re-solve míope exato com gap 0 nas 400 janelas, máximo de 5 ms. |
| scale84, 64 enlaces | MILP e CP-SAT esgotam os 10 s com gaps de 31,0% e 47,5% em relação à melhor solução conhecida. GW-SDP + local encontra a melhor conhecida em ~28 s. SA a partir da janela anterior fica a 1,7% em 0,8 s, dentro da janela de 2 s. |

- **Até 12–16 enlaces, o problema de canais é trivial classicamente.**
- **A partir de 48–64 enlaces, os solvers exatos não cabem na janela de 2 s.** As heurísticas clássicas (SA a partir da janela anterior, multistart) ficam a menos de 2% em menos de 1 s. Esse é o único regime em que uma heurística alternativa teria espaço. É também onde a fidelidade estimada de um circuito QAOA de 64 qubits colapsa (ver `nisq_analysis/results/v3/resource_scaling_v3.csv`).
- **O proxy QUBO não é o objetivo de serviço.**
  - Em static108 com 8 enlaces, o ótimo do proxy cumpre a meta de serviço (95% no prazo, 95% críticos) em 10/36 janelas.
  - O ótimo com restrição de serviço cumpre em 15/36 (`summary.json`, `alignment`).
  - No laço fechado, a referência lexicográfica de serviço (fora de QUBO) atinge 0,84 de sucesso de prazo, contra 0,77 do ótimo do proxy (`channel_closed_loop_summary.csv`).
  - Melhorar o proxy, seja por QAOA ou por qualquer solver, não garante serviço. Isso é uma limitação da formulação e deve constar no artigo.

## Consequência para o artigo

Nas escalas executáveis hoje em QPU (≤ 12 qubits), o QAOA não é competitivo com solvers clássicos exatos, nem em qualidade nem em tempo até a solução. O artigo deve:
- apresentar o QAOA como estudo de viabilidade e de engenharia NISQ (representação, adaptação temporal, compilação ciente de calibração);
- não apresentá-lo como solver superior;
- delimitar o regime clássico difícil (≥ 48–64 enlaces na janela de 2 s) como o alvo de longo prazo, com a projeção de fidelidade correspondente.
