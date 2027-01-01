# Campanha classica ampliada: resultados concluidos

**Parte classica concluida e auditada. A campanha fisica IBM e documentada separadamente.**

## Comparacao classica por tempo

16 instancias sinteticas predefinidas: oito de empacotamento (32/128/256/512
tarefas, duas sementes) e oito temporais (32/128 tarefas, duracoes ou duracoes
e demandas heterogeneas, dois niveis de contencao). Uma thread por solver.
As curvas sao extraidas de uma unica execucao de ate 60 s, incluindo warm start,
construcao do modelo e callbacks. Imports e geracao da entrada ficam fora.
O computador nao teve isolamento formal de carga. A heuristica termina em
100 reinicios ou 60 s e conserva sua melhor solucao nos pontos posteriores.

| Metodo | Instancias | Certificou <=1% em 1 s | Certificou <=1% em 60 s | Otimo certificado ao terminar |
|---|---:|---:|---:|---:|
| HiGHS | 16 | 15/16 | 16/16 | 12/16 |
| CP-SAT | 16 | 15/16 | 16/16 | 13/16 |
| Density-GRASP | 16 | 7/16 | 7/16 | 0/16 |

O gap certificado e (incumbente - limite inferior)/|incumbente|.
Nao utiliza um otimo futuro para atribuir certificacao a um instante passado.
O campo separado `gap_to_shared_final_bound_pct` usa conhecimento posterior
e nao deve ser confundido com certificacao disponivel online.

Qualidade das solucoes disponiveis, avaliada retrospectivamente com o
melhor limite inferior certificado ao fim da campanha:

| Metodo | Qualidade <=1% em 1 s | Qualidade <=1% em 60 s |
|---|---:|---:|
| HiGHS | 15/16 | 16/16 |
| CP-SAT | 16/16 | 16/16 |
| Density-GRASP | 8/16 | 8/16 |

Essa segunda tabela usa informacao obtida depois; nao atribui certificacao
retroativamente ao solver. Permite distinguir qualidade da solucao de
tempo para comprovar essa qualidade.

![Curvas classicas](<C:/Users/diego/Desktop/PROJETOS DE DESENVOLVIMENTO/Drones/complexity_study/results/extended/figures/classical_anytime.png>)


## Entregas

48 traces, 240 pontos por orcamento e seis comparacoes exatas das instancias acopladas de oito bits.

A copia revisada das fontes esta em manuscript_classical/ e manuscript_classical_updated.zip. Nao foi compilada a PDF por ausencia de um motor LaTeX local.
