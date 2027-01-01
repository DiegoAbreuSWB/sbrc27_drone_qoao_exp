# QAOA do artigo em hardware IBM Quantum

Este pacote executa os conflitos compactos do artigo em dispositivo fisico usando
Qiskit Runtime SamplerV2. Os dois modulos em `article_model/` sao copias dos arquivos
do projeto `qubo-uav-offloading`, preservadas para reproduzir a extracao dos conflitos.
O modelo e um surrogate compacto, nao o QUBO completo do escalonamento.

## Preparacao no Windows

Abra o PowerShell nesta pasta. Python 3.12 ou superior recomendado.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_local.py
```

No computador atual, tambem pode usar o ambiente existente:

```powershell
..\.venv_qiskit\Scripts\python.exe test_local.py
```

Versoes verificadas localmente: Qiskit 2.4.2, SciPy 1.18.0 e
qiskit-ibm-runtime 0.47.0. As versoes efetivamente usadas ficam no manifesto.

## Chave e instancia

`config.json` ja aponta para um arquivo `apikey.json` fora do repositório. A chave e lida
somente ao conectar; nao e copiada para os resultados nem salva no perfil Qiskit.
Formatos aceitos: JSON contendo `apikey`, `api_key`, `apiKey` ou `token`, ou string
JSON. Alternativamente, use a variavel de ambiente `IBM_QUANTUM_API_KEY`.

Se sua conta exigir identificacao da instancia, preencha `instance` com o CRN
do servico IBM Quantum. Tambem aceita `IBM_QUANTUM_INSTANCE`. Deixe `backend`
vazio para selecao automatica entre dispositivos acessiveis, operacionais e com
qubits suficientes; para comparar campanhas, prefira fixar o nome do dispositivo.

```powershell
.\.venv\Scripts\python.exe run_ibm.py backends
```

Este comando consulta a conta, mas nao envia circuitos.

## Executar em tres etapas

### 1. Preparar sem conexao com a IBM

```powershell
.\.venv\Scripts\python.exe run_ibm.py prepare --run runs/pilot
```

Seleciona a primeira instancia elegivel por tamanho, na ordem dos cenarios e sementes
do artigo. A selecao nao depende do sucesso QAOA. Otimiza angulos em simulacao exata
com grade inicial e COBYLA com multiplos inicios, em todas as profundidades.
Salva `plan.json` com os angulos congelados e referencias ideal e aleatoria,
e `manifest.json` com configuracao, versoes e hashes do modelo.

O piloto padrao tem 2/4/6/8 qubits, p=1/2/3, uma instancia por tamanho,
uma repeticao e 2048 shots: **12 circuitos, 24576 shots**. Nao e uma campanha
estatistica completa. Para uma campanha maior: `instances_per_size=3` e
`repetitions=3` produzem 108 circuitos e 221184 shots. Use outra pasta em `--run`.
As repeticoes no mesmo job nao representam dias distintos; para deriva temporal,
repita a campanha em pastas diferentes em momentos diferentes.

### 2. Enviar para hardware fisico

```powershell
.\.venv\Scripts\python.exe run_ibm.py submit --run runs/pilot
```

**Este comando consome sua cota/credito IBM.** O programa compila para a ISA do
backend, salva circuitos QPY, layout, portas, profundidade e propriedades do dispositivo,
e envia um job com todos os circuitos. Nao usa Session nem otimizacao na QPU.
`max_execution_time=600` limita o tempo de execucao do job; nao e uma estimativa de
duracao nem um limite financeiro. A fila e o consumo dependem do dispositivo/plano.

`job.json` registra o identificador imediatamente apos a submissao. Pode fechar o
terminal depois. Existe uma trava contra submissao duplicada. Se ocorrer erro entre
o envio e o registro do identificador, confira o painel IBM antes de qualquer nova
submissao. Nao apague a trava para repetir sem conferir se um job foi criado.

### 3. Recuperar

```powershell
.\.venv\Scripts\python.exe run_ibm.py collect --run runs/pilot
```

Se ainda estiver na fila, informa o estado e termina. Execute novamente depois.
Quando concluido, salva contagens brutas, `results.csv` e metricas de execucao.
Pode coletar novamente sem consumir shots adicionais.

Para acompanhar automaticamente ate terminar, use `run_ibm.py watch --run runs/pilot`.
Consulta o job a cada 30 segundos, sem enviar novos circuitos.

## Interpretacao

- `p_optimal`: probabilidade por shot de minimo do QUBO compacto, incluindo degenerescencia.
- `normalized_gap`: (custo medio - otimo)/(pior custo - otimo).
- `compact_feasible_probability`: ausencia do canto proibido em cada par.
- `full_schedule_feasible_probability`: viabilidade de capacidade apos aplicar os movimentos
  ao escalonamento completo. Isso nao equivale a cumprir todos os prazos.
- `expected_full_penalized_cost`: custo do escalonamento completo incluindo penalidades.
- Colunas `ideal_*` e `uniform_*`: referencias exatas sobre a mesma instancia.
- Intervalo Wilson: incerteza binomial dos shots; nao mede variacao entre jobs/dispositivos.

Os pares compactos sao desacoplados e pequenos: o otimo classico e calculado exatamente.
O experimento mede transferencia de angulos, profundidade e ruido fisico; nao demonstra
vantagem quantica. O custo de otimizar os angulos localmente e registrado em avaliacoes,
mas nao faz parte do tempo de QPU.

DD e gate twirling ficam desligados no piloto. Para compara-los, prepare uma nova
campanha alterando as opcoes e mantenha backend, instancias e orcamento iguais.

## Documentacao IBM consultada

- https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/qiskit-runtime-service
- https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/sampler-v2
- https://quantum.cloud.ibm.com/docs/en/guides/sampler-input-output
- https://quantum.cloud.ibm.com/docs/en/guides/sampler-noise-management
