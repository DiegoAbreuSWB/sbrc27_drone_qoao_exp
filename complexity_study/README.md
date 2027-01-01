# Fronteira de complexidade do offloading UAV

Este estudo local verifica a estrutura da bateria principal, mede familias
heterogeneas e gera QUBOs com conflitos acoplados por recursos reais.
Nao envia jobs ou utiliza a chave IBM.

## Executar

Na pasta `complexity_study`, no PowerShell:

```powershell
..\.venv_qiskit\Scripts\python.exe test_models.py
..\.venv_qiskit\Scripts\python.exe run_study.py
..\.venv_qiskit\Scripts\python.exe simulate_coupled.py
..\.venv_qiskit\Scripts\python.exe stress_frontier.py
..\.venv_qiskit\Scripts\python.exe summarize.py
```

Dependencias do estudo classico: NumPy e SciPy. A simulacao tambem usa Qiskit.
Pode usar outro ambiente com essas dependencias. Os modulos originais da bateria
principal sao as copias preservadas em `../ibm_quantum/article_model/`.

O resultado padrao fica em `results/pilot/`. O programa recusa sobrescrever uma
campanha existente. Para uma campanha maior ou no HPC:

```powershell
..\.venv_qiskit\Scripts\python.exe run_study.py --out results/extended --sizes 32 64 128 256 --seeds 10 --time-limit 60
```

Isso pode demorar: sao quatro familias x tres niveis de contencao x tamanhos x
sementes, mais a validacao principal, modelos binarios e ensaio de fluxo.
Um timeout de solver nao inclui o tempo de construir a matriz e nao e um teto
de tempo total para toda a campanha.

## Arquivos

- `models.py`: construcao esparsa, LP de fluxo, MILP, gerador heterogeneo e QUBO acoplado.
- `run_study.py`: campanha e relatorio automatico; manifesto com versoes e hashes.
- `test_models.py`: comparacoes com enumeracao e verificacoes independentes de energia.
- `simulate_coupled.py`: QAOA ideal p=1/2/3, angulos e metricas contra uniforme.
- `stress_frontier.py`: demandas 10-100 em um slot, quatro edges, limite por MILP.
- `summarize.py`: sintese em `RESULTADOS.md` e contagens de recursos do QUBO.
- `results/pilot/RELATORIO.md`: resultados observados e limites das conclusoes.
- `article_flow_validation.csv`: fluxo x MILP nas instancias do artigo.
- `difficulty_details.csv`: custos, tempos, limites matematicos, gaps e heuristicas.
- `coupled_models/*.json`: coeficientes exportados, alternativas, otimo e componentes.
- `coupled_qaoa/ideal_results.csv`: simulacao ideal dos novos modelos.

## Por que a bateria unitaria e uma rede

Na versao duracao=demanda=1, cada tarefa ocupa exatamente uma celula de recurso e
horario. A rede e: fonte -> tarefa -> celula -> destino, com capacidade unitaria
por tarefa, custo aditivo no arco da opcao e capacidade inteira por celula.
Nuvem pode ligar a tarefa diretamente ao destino. As equacoes usadas pelo LP
sao essa rede com os fluxos auxiliares eliminados. A integralidade da formulacao
de fluxo assegura uma solucao extrema inteira. O codigo checa isso numericamente;
recusa modelos de duracao/demanda nao unitarias e nunca arredonda um LP fracionario.
Os custos podem ser reais, inclusive negativos, sem quebrar essa propriedade.

## O caso geral pode ser dificil sem um limiar universal de tamanho

Com demandas inteiras arbitrarias, um subcaso contem mochila: um slot, um edge
de capacidade W, tarefa i com demanda w_i, custo edge K_i-v_i e custo cloud K_i,
com K_i>=v_i>=0. Usar edge equivale a selecionar itens de peso w_i e valor v_i.
Minimizar custo equivale a maximizar valor sob capacidade W. Opcao local pode
ser excluida ou dominada por cloud. Isso estabelece NP-dificuldade do modelo
generalizado (pesos arbitrarios codificados em binario), nao das instancias
restritas a demandas 1/2 deste piloto. Nao estabelece vantagem quantica.

## QUBO acoplado

Para cada tarefa, duas opcoes reais e mantidas. Uma e o baseline viavel por
chegada; a outra e sorteada entre as tres alternativas de menor custo que
disputam celulas ocupadas por outras tarefas, quando existem.

Com capacidade=demanda=1, a ocupacao da tarefa i na celula r e b_ir+d_ir*x_i.
O objetivo e custo real mais M vezes a soma dos produtos de ocupacao entre
pares de tarefas em cada celula. M=1+soma_i |c_i1-c_i0| supera a variacao
possivel de custo. Todo vetor inviavel recebe ao menos M; como existe um
baseline viavel, o minimo global e viavel. A expansao mantem todos os efeitos
de capacidade dessas duas opcoes, inclusive disputas entre varios conflitos.
O modelo nao e a selecao de pares independentes usada no artigo.

Na versao v2, parte dos ocupantes recebe cloud como segunda alternativa para
liberar capacidade e permitir trocas viaveis. A probabilidade fixa e 0,55,
independente do desempenho QAOA. A v1, preservada em arquivos separados,
forcava alternativas contestadas e podia deixar apenas o baseline viavel.

Esse QUBO e exato para o **subproblema restrito de duas opcoes**. Nao resolve
o problema completo. Sua penalidade fora da regiao viavel nao e a mesma do
artigo. Componentes conexas, densidade ou crescimento do numero de bits
nao bastam para afirmar dificuldade; verificar `largest_component` antes
de considerar o numero total de qubits significativo.

## Como avaliar vantagem futuramente

Fixar qualidade-alvo e probabilidade de sucesso. Medir tempo para alcancar o
alvo com metodos classicos fortes e com o fluxo completo quantico. Registrar
treinamento, compilacao, comunicacao, shots, verificacao e eventual reparo.
Tempo de fila deve aparecer separado do tempo computacional.
shots99=ceil(log(0.01)/log(1-s)) supoe shots independentes e parametros congelados.
Nao e um tempo de execucao e nao inclui treinamento. Nao extrapolar vantagem
a partir de poucas instancias ou comparar contra enumeracao quando existe
um algoritmo especializado melhor. Numero de variaveis nao e numero de
qubits fisicos tolerantes a falhas.

Referencias metodologicas:
- https://developers.google.com/optimization/flow/assignment_min_cost_flow
- https://arxiv.org/abs/2405.07624
- https://www.nature.com/articles/s41534-023-00718-4
