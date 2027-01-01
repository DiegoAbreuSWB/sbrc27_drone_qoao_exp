# Fronteira com demandas inteiras maiores

Subfamilia de um slot, quatro servidores, demandas 10-100 e nuvem sem limite.
Custos sinteticos com beneficios dependentes do destino. Mantem a atribuicao
destino/slot, isolando a dificuldade de empacotar demandas heterogeneas.
Nao representa os custos/demandas originais do artigo nem uma medicao de campo.

| Tarefas | Otimos certificados | Limites atingidos | Maior gap final (%) |
|---:|---:|---:|---:|
| 32 | 5/6 | 1 | 0.47230 |
| 64 | 2/6 | 4 | 0.11961 |
| 128 | 1/6 | 5 | 0.10301 |
| 256 | 0/6 | 6 | 0.08551 |

Limite configurado: 5.0 segundos por MILP (nao inclui construcao).
O gap final usa o limite dual do MILP e o incumbente. Uma solucao com gap
pequeno ja pode ser boa para operacao mesmo sem prova de otimalidade.
Timeout evidencia dificuldade deste solver/orcamento para certificar o otimo,
nao intratabilidade universal nem vantagem quantica. LP_bound e uma relaxacao
fracionaria, nunca apresentada como atribuicao executavel.
