# Baselines quânticos de estado da arte (T15): relatório

Todos os números são **[SIM-ID]**. Fontes: `results/full/summary.md`, `tests.csv`, `summary_by_arm.csv`; pré-registro em `preregistration.json`.

## Instâncias e controles

- **Instâncias:** 52 no total.
  - Canais: 42 (6, 10 e 12 enlaces; famílias clustered, corridor, crossing e spread).
  - Offloading: 10 (n = 8).
- **Braços:**
  - `SHOT`: COBYLA com 256 shots por avaliação, sem acesso à energia exata;
  - `SPSA`;
  - `CVAR10` e `CVAR25`;
  - `LR`: rampa linear, sem treino;
  - `TR`: transferência dos ângulos medianos da família;
  - `RQAOA_shot`;
  - `U0`/`W0`: p = 0, uniforme ou warm-start.
- **Referências circulares (só como limite superior):** `EXH_*`, `PLAN_*` e `RQAOA_exh` usam a tabela exaustiva de energias.

## Resultados principais (p_quality5 bruto, média por instância)

| Problema | Braço | p = 1 | p = 2 | p = 3 | Observação |
|---|---|---|---|---|---|
| canais | SHOT_std | 0,034 | 0,054 | 0,074 | |
| canais | LR_std (sem treino) | 0,036 | 0,066 | 0,091 | p = 10: 0,285; p = 20: 0,452 |
| canais | CVAR25_std | 0,037 | 0,061 | 0,080 | |
| canais | SHOT_warm | 0,317 | 0,342 | 0,357 | W0 (p = 0) = 0,215 |
| canais | RQAOA_shot | 0,984 | — | — | eliminação recursiva até subproblema exato pequeno |
| offloading | SHOT_std | 0,032 | 0,043 | 0,041 | |
| offloading | SHOT_warm | 0,590 | 0,617 | 0,632 | W0 = 0,418 |

### Testes pareados (canais, n = 42, Holm)

- **LR sem treino vs SHOT treinado, p = 2:** +0,012, IC95% [0,007; 0,018], Holm p = 8,1e-5. A rampa linear, sem custo de treino, supera o treino por shots com o mesmo p.
- **CVaR10 vs SHOT:** +0,003, Holm p = 0,22, não significativo.
- **TR vs SHOT:** +0,001, Holm p = 0,77, não significativo.
- **Custo de não usar a energia exata:**
  - padrão: SHOT_std − EXH_std = −0,008, Holm p = 3,7e-7;
  - warm-start: SHOT_warm − EXH_warm = −0,025, Holm p = 1,6e-6.
  - A não-inferioridade com margem de 20% é aceita nos dois ansätze.
- **Offloading (n = 10):** nenhuma diferença entre CVaR, LR, TR e SHOT após Holm.

### Após refinamento local

Todos os braços de QAOA convergem para p_quality5 de 0,54–0,58 em canais, e U0 + local já dá 0,587. O QAOA não agrega valor depois da busca local. Exceção: RQAOA = 0,984, mas o RQAOA é essencialmente uma redução clássica guiada por correlações, com um subproblema final resolvido exatamente.

## Leitura para o artigo

1. **Rampa linear (LR-QAOA).** É o baseline mais forte sem treino e o candidato natural a ansatz de transferência para C2. É coerente com o resultado de C2 de que `lr_qaoa` e `transfer_median` igualam o re-treino.
2. **Warm-start.** É o fator dominante de qualidade bruta (×10 sobre o padrão), mas herda o incumbente clássico: W0 sozinho já dá 0,215 (canais) e 0,418 (offloading).
3. **RQAOA.** Tem desempenho próximo de 1 em n ≤ 12, mas em hardware exigiria uma rodada de QPU por eliminação. Deve ser apresentado como estado da arte de referência, sem extrapolação para hardware.
4. **Escopo.** Nenhum braço quântico supera os solvers clássicos exatos nestas escalas (ver `classical_benchmark/REPORT.md`).
