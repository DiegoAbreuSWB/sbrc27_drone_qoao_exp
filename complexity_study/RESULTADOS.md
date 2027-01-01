# Resultados: estrutura classica, dificuldade e proximos testes quanticos

Este estudo foi executado localmente. Nenhum novo job IBM foi submetido.

## 1. A bateria principal admite solucao exata de rede

Fluxo de custo minimo e MILP concordaram nas **350 instancias**.
A formulacao de rede vale para duracao e demanda unitarias, capacidades inteiras
e custos aditivos; o LP foi verificado inteiro e viavel. Nao foi arredondado.
Portanto, a expansao QUBO nao deve ser usada para concluir dificuldade do
problema original dessa bateria. Agora existe um baseline exato adicional.

| Cenario | Custo otimo medio por fluxo | Tempo mediano fluxo (ms) |
|---|---:|---:|
| tiny_exact | 34.000 | 2.758 |
| small_medium | 72.000 | 5.945 |
| small_high | 74.000 | 6.000 |
| medium_high | 130.000 | 6.923 |
| larger_high | 112.000 | 7.993 |
| multi_edge_medium | 107.000 | 7.863 |
| multi_edge_high | 88.000 | 10.648 |

## 2. A heterogeneidade pequena ainda foi facil

Nas 108 instancias com 8/24/64 tarefas, quatro familias e tres niveis de
contencao, 108 tiveram otimo certificado.
O maior tempo total do MILP foi 0.3100 s.
Isso descreve este piloto; nao estabelece uma garantia geral.

## 3. Demandas maiores dificultaram a certificacao

Subfamilia sintetica: um slot, quatro servidores, demandas inteiras 10-100,
beneficio dependente do servidor, nuvem de capacidade ilimitada. Dois niveis
de capacidade e tres sementes por tamanho. Limite MILP: cinco segundos.

| Tarefas | Otimo certificado | Limite atingido | Maior gap final (%) |
|---:|---:|---:|---:|
| 32 | 5/6 | 1 | 0.4723 |
| 64 | 2/6 | 4 | 0.1196 |
| 128 | 1/6 | 5 | 0.1030 |
| 256 | 0/6 | 6 | 0.0855 |

Todas as instancias tiveram incumbente viavel. Os gaps sao limites
certificados da distancia ao otimo, nao distancias medidas a um otimo desconhecido.
**A dificuldade observada e provar otimalidade exata; nao produzir respostas
com erro certificado abaixo de 1%.** Nao existe limiar universal em 32 tarefas:
sementes, capacidades, solver e orcamento mudam o resultado.

## 4. QUBOs novos com acoplamentos reais

Foram gerados 18 modelos v2 de 8/12/16/24/32/64 bits. As interacoes vem de
disputas reais pelas celulas de recurso, incluindo ocupacao multi-slot.
Ate 16 bits, enumeracao direta do QUBO e MILP concordaram. Todos os modelos
foram resolvidos pelo MILP; maior tempo: 0.0277 s.
Logo, conectividade resolveu a separabilidade do modelo antigo, mas ainda nao
produziu evidencia de dificuldade classica. Sao vizinhancas de duas alternativas
por tarefa, nao equivalentes ao problema completo.
Maior componente observada: 49 variaveis.
Em 14/18 instancias,
o otimo melhorou o baseline por chegada. Componentes desconectadas ainda podem
ser resolvidas separadamente: tamanho nominal nao equivale a dificuldade.
A versao v1 foi preservada nos arquivos com sufixo `_v1`: produzia modelos
conectados, mas alguns tinham apenas o baseline viavel. A v2 inclui movimentos
de liberar uma celula para cloud para permitir trocas viaveis. Essa revisao
usa viabilidade e estrutura, nunca o desempenho QAOA como criterio.

## 5. QAOA ideal nos modelos novos

Todos os seis modelos de 8/12 bits foram avaliados em p=1/2/3, com tres
inicios COBYLA e ate 100 avaliacoes por inicio. Nao houve selecao por sucesso.
Probabilidades exatas por statevector, sem ruido ou amostragem fisica.

| Bits | p | Sucesso medio por shot | Uniforme medio | Viabilidade media | Treinamento mediano (s) |
|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 2.664% | 0.391% | 56.272% | 1.844 |
| 8 | 2 | 3.366% | 0.391% | 74.313% | 3.438 |
| 8 | 3 | 3.585% | 0.391% | 77.396% | 4.449 |
| 12 | 1 | 0.243% | 0.024% | 38.121% | 4.698 |
| 12 | 2 | 0.321% | 0.024% | 54.602% | 7.207 |
| 12 | 3 | 0.393% | 0.024% | 57.059% | 8.905 |

Melhorar a probabilidade sobre uniforme nao estabelece vantagem sobre MILP.
A simulacao e o treinamento aqui dependem de enumeracao classica dos custos;
nao constituem um algoritmo escalavel para os tamanhos maiores. Os tempos
medidos nao tiveram isolamento de carga. `ideal_shots99` e uma estimativa
de amostras independentes com angulos fixos e exclui treinamento.

## 6. O que a contagem de qubits permite estimar

`resource_estimates.csv` conta variaveis one-hot e slack para o modelo completo
das 108 instancias do piloto. As contagens sao qubits logicos de decisao para
uma codificacao direta; nao incluem correcao de erros. Os termos quadraticos
sao um limite superior porque uma interacao pode aparecer em varias restricoes.
Nao sao uma previsao de vantagem ou de quantos qubits fisicos serao necessarios.

Na familia de demandas maiores, a codificacao direta usa 5N variaveis de
atribuicao (quatro edges e cloud) mais slack. As contagens por instancia estao
em `results/packing_frontier/resource_estimates.csv`. Isso nao e uma codificacao
minima e nao e equivalente a contar apenas N variaveis da vizinhanca binaria.

Memoria de um statevector denso complex128: 16*2^n bytes; por exemplo,
24 qubits: 256 MiB; 32: 64 GiB; 40: 16 TiB. Isso e custo de uma tecnica de
simulacao, nao limite para resolver classicamente o problema de otimizacao.
Decomposicao, redes tensoriais e solvers de otimizacao podem explorar estrutura.

## 7. Proxima campanha recomendada

1. Medir curvas de custo e gap por tempo (0,1 / 1 / 5 / 30 / 60 s),
   separando encontrar boas solucoes de certificar o otimo.
2. Adicionar CP-SAT e heuristicas especializadas de multiple knapsack.
3. Testar os novos modelos acoplados pequenos na IBM, com protocolo
   previamente fixado e mesmas instancias/angulos/budgets das simulacoes.
4. Ampliar conflitos mantendo contencao, conectividade e diversidade de
   alternativas; verificar se a dificuldade persiste com baselines fortes.
5. Somente depois ajustar curvas e apresentar projecoes condicionais de
   cruzamento. Os dados atuais nao sustentam um numero de qubits para vantagem.

## Reproducao e dados

- `README.md`: comandos e derivacao matematica.
- `results/pilot/`: validacao, dificuldade, modelos, QAOA ideal e recursos.
- `results/packing_frontier/`: subfamilia de demandas maiores.
- `test_models.py`: nove testes, incluindo enumeracao e reproducibilidade entre processos.

Fontes metodologicas: [atribuicao por fluxo](https://developers.google.com/optimization/flow/assignment_min_cost_flow),
[benchmarking justo](https://arxiv.org/abs/2405.07624) e
[limiares de amostragem QAOA](https://www.nature.com/articles/s41534-023-00718-4).
