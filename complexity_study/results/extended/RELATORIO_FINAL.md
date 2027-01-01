# Campanha ampliada: resultados e limites

**Campanha concluida.**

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

## Hardware fisico: repeticao e controle de ruido

Jobs coletados: 4/4. Cada job: 21 circuitos e 2048 shots por circuito.
Incluem os 12 circuitos originais e nove circuitos acoplados (tres instancias
de oito qubits em p=1/2/3). Parametros e compilacao ISA sao os mesmos nos
perfis. Basic: DD/twirling desligados. Suppressed: DD e gate twirling ligados,
32 randomizacoes x 64 shots. A ordem dos perfis e invertida na segunda rodada.
As submisssoes da segunda rodada so ocorrem pelo menos dez minutos depois
do termino dos dois jobs da primeira. A separacao real aparece nos timestamps.

| Modelo | p | Basico: sucesso medio | Com controle: sucesso medio | Diferenca media (pp) |
|---|---:|---:|---:|---:|
| independent_pairs, 8 qubits | 1 | 0.073% | 0.000% | -0.073 |
| independent_pairs, 8 qubits | 2 | 43.945% | 47.168% | +3.223 |
| independent_pairs, 8 qubits | 3 | 76.465% | 76.025% | -0.439 |
| coupled_v2, 8 qubits | 1 | 2.775% | 2.368% | -0.407 |
| coupled_v2, 8 qubits | 2 | 2.897% | 2.767% | -0.130 |
| coupled_v2, 8 qubits | 3 | 3.076% | 2.238% | -0.838 |

Qualidade e viabilidade nos modelos acoplados (medias descritivas):

| Perfil | p | Viabilidade | Solucao viavel a <=1% do otimo conhecido |
|---|---:|---:|---:|
| basic | 1 | 52.637% | 2.775% |
| basic | 2 | 65.186% | 2.897% |
| basic | 3 | 63.460% | 3.076% |
| suppressed | 1 | 52.075% | 2.368% |
| suppressed | 2 | 62.728% | 2.767% |
| suppressed | 3 | 60.173% | 2.238% |

A qualidade de 1% usa o otimo classico previamente conhecido deste
subproblema; nao e uma certificacao autonoma produzida pela QPU.
Ela distingue qualidade de amostra de prova de otimalidade.


Uso acumulado de QPU informado pela IBM nos jobs coletados: 56.000 segundos.
Diferencas de perfil sao descritivas. Dois jobs/rodadas nao isolam deriva
temporal nem permitem atribuir uma diferenca exclusivamente a DD ou twirling.
Como ambos sao ativados juntos, este desenho estima o efeito do pacote de
controle, nao de cada tecnica isoladamente. Wilson por shots nao captura
correlacoes entre randomizacoes ou variacao entre dias.

Horarios reais em America/Sao_Paulo:

| Job | Inicio | Fim | Uso QPU (s) |
|---|---|---|---:|
| round1_basic | 2026-11-08 04:32:33 | 2026-11-08 04:32:50 | 13.000 |
| round1_suppressed | 2026-11-08 04:32:38 | 2026-11-08 04:33:05 | 15.000 |
| round2_basic | 2026-11-08 04:49:50 | 2026-11-08 04:50:06 | 13.000 |
| round2_suppressed | 2026-11-08 04:49:47 | 2026-11-08 04:50:19 | 15.000 |

Separacao observada entre rodadas: 16.70 minutos.

![Repeticoes no hardware](<C:/Users/diego/Desktop/PROJETOS DE DESENVOLVIMENTO/Drones/complexity_study/results/extended/figures/hardware_replications.png>)

## Mesmas instancias acopladas: baseline classico

| Instancia | Solver | Custo | Tempo total (s) |
|---|---|---:|---:|
| coupled_8_4000800 | HiGHS | 258.000 | 0.00310 |
| coupled_8_4000800 | CP-SAT | 258.000 | 0.00676 |
| coupled_8_4000801 | HiGHS | 185.000 | 0.00250 |
| coupled_8_4000801 | CP-SAT | 185.000 | 0.00377 |
| coupled_8_4000802 | HiGHS | 382.000 | 0.00367 |
| coupled_8_4000802 | CP-SAT | 382.000 | 0.00648 |

## Interpretacao e limites

Estas instancias pequenas permitem otimizacao classica exata. Obter sucesso
acima de amostragem uniforme na QPU nao estabelece vantagem sobre esses
baselines. Os tempos QPU sao fornecidos por job, nao por circuito: nao foram
divididos artificialmente pelo numero de circuitos para alegar speedup.
O treinamento local medido dos modelos acoplados permanece nos resultados
ideais; a preparacao ideal usa enumeracao e nao escala para modelos grandes.
Alguns tempos de preparacao do piloto original nao foram medidos. Portanto,
nao existe aqui um benchmark quantico completo de ponta a ponta para declarar
vantagem. A comparacao operacional deve incluir todos esses custos.

Nao foi ajustado ponto de cruzamento nem numero de qubits para vantagem.
O resultado suportado e validacao fisica, repetibilidade descritiva e
mapeamento empirico da dificuldade de encontrar versus certificar solucoes.

## Reproducao

- `extended_campaign.py`: protocolo e traces classicos.
- `anytime_solvers.py`: HiGHS, CP-SAT e GRASP com densidade/trocas.
- `../../..//ibm_quantum/campaign.py`: preparacao, submissao e coleta da QPU.
- `protocol.json` e manifesto da QPU: sementes, versoes e hashes.
- `anytime_curves.csv`: curvas em 0,1/1/5/30/60 s.
- `hardware_all_results.csv`: contagens resumidas, ideal e uniforme.
- Arquivos brutos e propriedades dos backends ficam nas pastas dos jobs.
