# Campanha ampliada e revisao do artigo

## Protocolo

O estudo classico e fixado em `results/extended/protocol.json`. Sao 16 casos,
tres metodos e uma execucao por metodo/caso. Limite de 60 s, uma thread;
os pontos 0,1/1/5/30/60 s usam os traces de progresso, sem reiniciar o solver.
HiGHS e CP-SAT usam a mesma construcao inicial baseada em beneficio/demanda.
O terceiro metodo e GRASP com construcao por densidade, movimentos viaveis,
eviccao lucrativa de um ocupante para cloud e limite de 100 reinicios.
O limite inferior LP da heuristica e uma relaxacao certificada, nao uma atribuicao.

O tempo inclui a construcao da solucao inicial, o modelo e callbacks. Imports
e geracao da entrada ficam fora. Os metodos sao executados em sequencia;
nao existe isolamento formal do sistema operacional. As consultas da IBM
e atividades de preparacao podem ocorrer no mesmo computador.

## Reproducao

No PowerShell, nesta pasta, usando o ambiente existente:

```powershell
..\.venv_qiskit\Scripts\python.exe -m pip install -r requirements_extended.txt
..\.venv_qiskit\Scripts\python.exe test_anytime.py
..\.venv_qiskit\Scripts\python.exe extended_campaign.py --out results/extended_new
```

Para analise da campanha padrao ja concluida:

```powershell
..\.venv_qiskit\Scripts\python.exe analyze_extended.py
..\.venv_qiskit\Scripts\python.exe build_manuscript_update.py
```

O script de revisao exige os quatro jobs coletados e a analise final. Gera uma
copia de fontes LaTeX em `results/extended/manuscript` e um ZIP para Overleaf.
Usa como origem `../current_paper_revision/working`, preservando essa pasta.
Acrescenta fluxo exato, estrutura do subcaso unitario, novos baselines e testes
fisicos. A fonte nao implica um PDF compilado: isso depende de LaTeX/Overleaf.

## Hardware

O manifesto esta em `../ibm_quantum/runs/replication_coupled/manifest.json`.
21 circuitos por job, dois perfis e duas rodadas: 84 circuitos / 172032 shots.
Dispositivo fixo: ibm_fez; shots=2048, angulos e ISA identicos entre perfis.
Basic: DD/twirling desligados. Suppressed: ambos ligados, 32 randomizacoes x 64.
Rodada 1: basic depois suppressed; rodada 2: ordem invertida. A rodada 2 so e
submetida dez minutos ou mais apos o fim dos dois jobs da rodada 1.

Os 12 circuitos originais sao repetidos, com as mesmas instancias/angulos.
Os outros nove sao todas as tres instancias acopladas v2 de oito qubits em
p=1/2/3. Nao ha selecao baseada nos novos resultados. Cada job consome cota IBM;
os comandos abaixo sao para acompanhamento, sem novas submissoes fora do protocolo.

```powershell
..\.venv_qiskit\Scripts\python.exe ..\ibm_quantum\campaign.py collect
```

`campaign.py watch` acompanha e tambem pode enviar a segunda rodada prevista
quando a separacao temporal e atendida. Travas de submissao impedem duplicatas.
Se um envio falhar antes de salvar o ID, conferir o painel IBM antes de alterar
a trava. A chave permanece fora dos resultados e nao e copiada para o pacote.

## Limites de interpretacao

- Curvas usam apenas o que ja era conhecido no instante correspondente.
- Distancia retrospectiva ao melhor limite final aparece em coluna separada.
- A meta operacional predefinida e distancia certificada <=1% em 1 segundo.
- Tempos de fila e uso QPU nao sao a mesma medida; o uso e informado por job.
- Medias de dois momentos e tres instancias sao descritivas; nao generalizar
  superioridade de controle de ruido. DD/twirling sao testados como um pacote.
- Correlacoes entre shots/randomizacoes e deriva entre jobs nao sao capturadas
  pelo intervalo Wilson por shots.
- As instancias quanticas pequenas sao comparadas a solvers classicos exatos
  do mesmo subproblema. Melhoria sobre uniforme nao e vantagem sobre esses solvers.
- O treinamento ideal usa enumeracao e alguns tempos do piloto antigo nao foram
  medidos. Nao se declara uma comparacao completa de velocidade ponta a ponta.
- Nao existe extrapolacao de cruzamento ou numero de qubits para vantagem.

Referencias usadas na implementacao:
- https://ergo-code.github.io/HiGHS/dev/callbacks/
- https://developers.google.com/optimization/cp/cp_solver/
- https://quantum.cloud.ibm.com/docs/en/guides/sampler-noise-management
