# Estudo inicial de complexidade e recursos quanticos

## Resultado verificado

Fluxo de custo minimo e MILP concordaram em **350/350**
instancias da bateria principal. O fluxo foi resolvido como LP de rede esparso, com
verificacao explicita de integralidade e viabilidade, sem arredondar uma relaxacao geral.
Isso vale para demanda e duracao unitarias, capacidades inteiras e custos aditivos.
Nao implica que as versoes heterogeneas tenham a mesma estrutura.

## Campanha de dificuldade

Foram resolvidas 108 instancias distintas. Limite por MILP: 5.0 segundos;
gap solicitado: zero. Tempo inclui construcao esparsa e otimizacao. Sao tempos locais,
na mesma maquina, sem isolamento de carga: nao comparar diretamente a tempos antigos.

| Familia | Tarefas | Otimos certificados | Mediana (s) | Maximo (s) |
|---|---:|---:|---:|---:|
| unit | 8 | 9/9 | 0.0237 | 0.0404 |
| duration | 8 | 9/9 | 0.0192 | 0.0465 |
| demand | 8 | 9/9 | 0.0183 | 0.0356 |
| joint | 8 | 9/9 | 0.0397 | 0.0731 |
| unit | 24 | 9/9 | 0.0278 | 0.0602 |
| duration | 24 | 9/9 | 0.0277 | 0.0616 |
| demand | 24 | 9/9 | 0.0444 | 0.0730 |
| joint | 24 | 9/9 | 0.0365 | 0.1395 |
| unit | 64 | 9/9 | 0.0533 | 0.0707 |
| duration | 64 | 9/9 | 0.0566 | 0.2238 |
| demand | 64 | 9/9 | 0.0732 | 0.1388 |
| joint | 64 | 9/9 | 0.1171 | 0.3100 |

`unit`: demanda/duracao 1; `duration`: duracoes 1-3; `demand`: demandas 1-2;
`joint`: ambas. Em cada tamanho e semente a identidade das tarefas e compartilhada
entre niveis de contencao; capacidades por celula 8/4/2. Horizonte: 8 slots;
2 edges. Nuvem sem limite garante uma alternativa de capacidade viavel. Prazos sao
penalidades, nao restricoes duras. Sao geradores sinteticos novos, nao traces reais.

As heuristicas usam os mesmos movimentos do artigo e, nos dois recozimentos,
250 iteracoes x 2 reinicios. Tempos incluem a verificacao de capacidade; o mesmo
numero de iteracoes nao e igualdade de tempo. A inicializacao usa a melhor de quatro
gulosas; o custo dessa selecao esta nas linhas das gulosas, nao nos tempos dos recozimentos.
Nao somar esses tempos como se fossem execucoes independentes de ponta a ponta.

## Modelos binarios com interacoes reais

Uma variavel por tarefa escolhe entre duas alternativas reais de destino/inicio.
Contam-se todos os slots ocupados, com capacidade e demanda unitarias. A penalidade
por cada par simultaneo em uma celula e expandida exatamente em termos lineares e
quadraticos. Nao foram adicionados acoplamentos aleatorios. A penalidade supera a
variacao total dos custos e o baseline viavel esta no espaco de busca: o minimo global
do QUBO e viavel. Para cargas maiores que dois, esta penalidade por pares difere
numericamente da penalidade de overflow quadratico do artigo, embora preserve os
otimos viaveis sob o limite escolhido. E um novo modelo restrito, nao o QUBO completo.

Os modelos ate 16 bits foram conferidos por enumeracao direta contra MILP.
Os demais possuem apenas a certificacao do MILP quando `status=OPTIMAL`.

| Qubits de decisao | Maior componente por semente | Maximo MILP (s) |
|---:|---|---:|
| 8 | 4, 5, 3 | 0.0277 |
| 12 | 6, 6, 4 | 0.0030 |
| 16 | 7, 7, 14 | 0.0023 |
| 24 | 13, 18, 8 | 0.0027 |
| 32 | 27, 29, 25 | 0.0219 |
| 64 | 23, 48, 49 | 0.0173 |

Componentes pequenos permitem decomposicao. Conectividade e densidade nao provam
dificuldade classica. Mesmo modelos conectados precisam enfrentar baselines fortes.
Os JSON em `coupled_models/` preservam coeficientes, alternativas, sementes e otimos.

## Escala da familia facil

9 instancias adicionais, com 100/500/1000 tarefas, foram executadas por fluxo.
Otimos certificados: 9/9.
Maior tempo total observado: 0.3981 segundos.

## O que se pode concluir

Otimos MILP certificados no piloto: 108/108.
Nao encontrar dificuldade neste recorte nao prova facilidade para toda a familia;
um timeout tambem nao prova intratabilidade para todos os algoritmos classicos.
Nao foi estimado um numero de qubits para vantagem quantica e nao foi extrapolado
um ponto de cruzamento sem dados. A contagem de qubits abaixo e um recurso da
codificacao, nao uma previsao de vantagem.

Proxima campanha: ampliar tamanhos, pressionar janelas temporais e recursos,
incluir CP-SAT/solvers especializados, medir curvas de qualidade versus tempo e
usar os modelos acoplados em simulacao e depois em QPU. Nao selecionar instancias
com base em bom desempenho QAOA. Separar encontrar boa solucao de provar otimalidade.

Nenhum novo job IBM foi enviado por este estudo.
