# C1 — Representação do offloading guiada por LP: relatório

**Escopo.** 20 instâncias de avaliação (coorte TEST: 16 e 32 tarefas × 10 sementes; ≈24 opções destino×instante por tarefa).
- Pré-registro: `preregistration.json`, congelado em 2026-12-14T01:33Z, antes de qualquer resultado TEST.
- Análise: `analyze_representation.py`. Saídas em `results/full/analysis/` (`summary.json` e CSVs).
- Rótulos: [CLÁSS] para oráculos e LNS exato; [SIM-ID] para LNS com QAOA amostrado ideal; [SIM-R] para o estágio de ruído (Q = 8, modelo S5).
- Etapa de ruído: concluída em 2026-12-14 (20/20 instâncias). Análise refeita em `logs/representation_analysis_noise.log`.

**Desvio declarado.** `results/full/selection.json` foi calculado sobre o oráculo da coorte de avaliação, mas a regra pré-registrada fala em DEV. A seleção feita só com DEV (`results/smoke/selection.json`, observada antes do congelamento) escolheu o mesmo gerador, `lp_pa`. Portanto o desvio não altera nenhuma análise.

## Hipóteses pré-registradas

**H4 (controle): a relaxação LP é integral?**
- Só em **5 de 20** instâncias (4/10 com n = 16; 1/10 com n = 32).
- Gap LP médio de 1,8% (máx. 6,6%); 3,8–6,2 tarefas fracionárias em média.
- O LP sozinho, portanto, *não* resolve o problema. Ainda assim, o MILP completo (HiGHS) resolve cada instância em ≤ 0,14 s [CLÁSS].
- O rascunho anterior do artigo supunha integralidade (estrutura de fluxo). **Os dados não sustentam essa suposição** e o texto foi corrigido.

**H1 (primária): ACEITA.**
- O ótimo restrito conjunto com `lp_pa` e k = 3 fica a **0,84%** do ótimo completo (IC95% [0,32; 1,52]).
- O guloso ciente de prioridade fica a 34,4%: 20/20 vitórias, Wilcoxon unilateral p = 9,5e-7.
- Referência: as duas alternativas fixas (v2, k = 2) ficam a 74,0%.

**H2: ACEITA em todos os k.** Candidatos guiados por LP têm gap menor que os ranqueados por custo isolado, com 20/20 instâncias e Holm p = 2,9e-6 em cada caso:

| k | lp_pa | cost_pa | lp_ga | cost_ga |
|---|---|---|---|---|
| 2 | 6,03% | 32,97% | 12,66% | 103,34% |
| 3 | 0,84% | 29,61% | 0,92% | 86,23% |
| 4 | 0,37% | 14,26% | 0,42% | 48,42% |

**H3 (decomposição do erro em Q = 8): formalmente aceita, mas incompleta.**
- O erro de seleção (k = 3: 0,84%) é maior que o erro do QAOA (0,00 em todas as codificações: em blocos de 8 qubits, 256 shots bastam para encontrar o ótimo do bloco) e que o de ruído.
- **Ruído: 0,00 em 20/20 instâncias e em todas as codificações** [SIM-R].
  - A LR-QAOA sob o ruído do S5 termina o LNS com exatamente o mesmo gap da LR-QAOA ideal, com o mesmo orçamento de shots.
  - **Leitura honesta:** isto *não* mostra robustez a ruído. Em blocos de 8 qubits (256 estados), o orçamento de shots satura o bloco: até a amostragem uniforme chega a ≤ 0,2 p.p. do mesmo gap final (por exemplo, k = 3 binária: 30,79% contra 30,65%), e fica igual após o refinamento.
  - Neste tamanho, o experimento não tem poder para medir o efeito do ruído. Diz apenas que o ruído não é o gargalo enquanto os blocos forem tão pequenos.
- O componente que domina é um que a hipótese não nomeou: **a decomposição em blocos (LNS)**.

| k | codificação | tarefas/bloco | seleção | LNS exato, 2 passadas (− seleção) | QAOA | ruído |
|---|---|---|---|---|---|---|
| 2 | binária | 8 | 6,0% [2,6; 10,4] | 9,5% [5,0; 14,7] | 0,0 | 0,0 |
| 2 | one-hot | 4 | 6,0% [2,6; 10,4] | 23,4% [9,4; 46,2] | 0,0 | 0,0 |
| 3 | binária / domain-wall | 4 | 0,8% [0,3; 1,5] | 29,8% [14,2; 55,9] | 0,0 | 0,0 |
| 3 | one-hot | 2 | 0,8% [0,3; 1,5] | 32,4% [17,3; 58,1] | 0,0 | 0,0 |

## Recursos e escala

O problema restrito conjunto não cabe num dispositivo NISQ. Com k = 3:
- binária: 32/64 qubits (n = 16/32), com termos de até 4 corpos e ≈2.000/7.300 CX lógicos;
- domain-wall: 32/64 qubits, 2 corpos, ≈345/1.114 CX, mas penalidade/espalhamento de 14–29, o que piora o condicionamento;
- one-hot: 48/96 qubits, 2 corpos.

**LNS exato** (blocos de 2–20 tarefas, partida no guloso ciente de prioridade, 34,4%):
- após 2 passadas: 8,7% (k = 2, 16 tarefas/bloco) a 33,3% (k = 3, one-hot, 2 tarefas/bloco);
- após 4 passadas: 7,7% a 32,4%.

Ou seja, com blocos que cabem em ≤ 20 qubits, a busca local por blocos perde a maior parte do ganho de representação.

**Blocos compilados** [COMP] (`results/full/compile/`; etapa descritiva, sem hipótese)
- Escopo: 2 instâncias (n = 16 e 32), LR-QAOA com p = 1 nos dois primeiros blocos completos da passada 0.
- Alvo: subconjunto operável do `ibm_fez` S5, então elementos inoperantes ficam excluídos por construção. Compilado com `RAYON_NUM_THREADS=1`.
- Correção: nos blocos de ≤ 12 qubits, a distribuição do circuito compilado coincide com a simulação numpy (TV ≤ 3,3e-13).
- Portas CZ por bloco com Q = 20 e k = 3 (`lp_pa`), médias de n = 16 / n = 32:

| Codificação | CZ (n = 16 / 32) | Motivo |
|---|---|---|
| binária | 2.351 / 2.462 | termos de até 4 corpos |
| domain-wall | 499 / 388 | |
| one-hot | 168 / 191 | blocos menores (18 qubits usados) |

- Com p = 1, os blocos binários de 20 qubits já passam de 2.000 CZ. Isso coloca a codificação binária fora do alcance NISQ, apesar de usar menos qubits.
- *Correção de bug (desvio declarado):* a primeira execução desta etapa falhou porque `qubits` era passado duas vezes ao `dict()`. Corrigido em `run_representation.py`, sem mudança de método.
  - O código pré-registrado (SHA-256 `40431cd9…`, em `preregistration.json`) rodou todas as etapas com hipótese: oráculo, seleção, LNS, QAOA e ruído (manifestos `20261214T013304Z` e `20261214T023548Z`).
  - Só a etapa descritiva de compilação rodou com o código corrigido (`08cf82e6…`, manifesto `20261214T044241Z`).

## QAOA nos blocos [SIM-ID]

- **No nível do bloco**, a LR-QAOA (p = 4, Δ calibrado em DEV) coloca 2,7–310× mais probabilidade no ótimo do bloco que a amostragem uniforme.
- **No resultado final do LNS**, LR-QAOA bruta contra uniforme bruta difere significativamente em **4 de 20** configurações do gerador `lp_pa`. São todas com k = 2 e Q = 16–20 qubits:

| Configuração | LR | uniforme | Holm p |
|---|---|---|---|
| binária, Q = 16 | 9,5% | 19,7% | 0,018 |
| binária, Q = 20 | 10,2% | 22,3% | 3e-4 |
| one-hot, Q = 16 | 16,1% | 34,3% | 0,018 |
| one-hot, Q = 20 | 20,0% | 34,3% | 0,040 |

- **Com o mesmo refinamento local** aplicado às amostras, nenhuma diferença é significativa: **0/28**, incluindo v2.
- **QAOA treinado por shots vs LR:** sem diferença em nenhuma configuração (Holm p = 1).

## Leitura para o artigo

- **O que C1 sustenta [CLÁSS]:** a escolha das k alternativas por LP reduz a perda de representação de 74% (fixas) para 0,8% com k = 3. É uma contribuição de *modelagem* para qualquer otimizador de blocos, quântico ou clássico.
- **O que C1 não sustenta:**
  - nenhum ganho de solução sobre o MILP, que é exato em ≤ 0,14 s;
  - nenhum ganho do QAOA sobre a amostragem com refinamento local.
- **Limite NISQ quantificado:** o QUBO conjunto restrito exige 32–96 qubits, e a decomposição em blocos de ≤ 20 qubits devolve um gap de 9–33%.
