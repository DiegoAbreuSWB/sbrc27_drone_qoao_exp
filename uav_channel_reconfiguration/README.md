# Reconfiguração de canais UAV — estudo reproduzível

O modelo, cenários, baselines, QAOA, transferência temporal e noise models foram
implementados e executados. O piloto adicional de quatro qubits foi submetido à IBM
em 08/11/2026, job `dbo80n0qtr0c73ae50ig`, backend `ibm_fez`.
O estado e as contagens, quando disponíveis, ficam em `results/ibm_pilot4`.

## Entregas principais

- `MODELAGEM.md`: hipóteses, física, QUBO e limitações.
- `results/main/RELATORIO.md`: resultados e figuras da nova campanha.
- `results/main/ANALISE_IBM_ANTERIOR.md`: análise dos quatro jobs anteriores concluídos.
- `results/ibm_pilot4/`: piloto de quatro qubits em p=1, standard e warm.
- `results/ibm_ready/`: seis circuitos de seis qubits, p=1/2/3.

O resultado principal é uma transferência útil na distribuição bruta. Depois do
mesmo refinamento clássico, não há ganho independente consistente sobre os controles.
Os baselines clássicos são fortes. O piloto pequeno valida codificação e ruído;
não é evidência de vantagem computacional.

## Reproduzir localmente

Recomendado Python 3.12. No PowerShell, nesta pasta, pode usar o ambiente já existente:

```powershell
..\.venv_qiskit\Scripts\python.exe -m pip install -r requirements.txt
..\.venv_qiskit\Scripts\python.exe test_model.py
..\.venv_qiskit\Scripts\python.exe run_study.py --out results/new_run
..\.venv_qiskit\Scripts\python.exe noise_study.py --source results/new_run
..\.venv_qiskit\Scripts\python.exe noise_study.py --source results/new_run --controls
```

Os diretórios de resultados não são sobrescritos. `analyze.py` analisa por padrão
a campanha `results/main` fornecida. `reevaluate_sdp.py` documenta e refaz a
formulação numérica equivalente do SDP; o primeiro resultado fica preservado.

## Piloto de quatro qubits na IBM

Dois circuitos, 2048 shots cada, já preparados e validados com Aer. O preview
FakeFez usa 24 portas CZ por circuito e profundidades de 85/80. O resultado no
hardware pode diferir; o programa recompila para o target/calibração atuais.

Arquivos:

- `logical_0.qasm`: QAOA standard de quatro qubits, p=1.
- `logical_1.qasm`: variante warm, p=1.
- `logical_circuits.qpy`: ambos os circuitos lógicos.
- `fake_isa_preview.qpy`: preview compilado no snapshot FakeFez.
- `plan.json`: modelo, posições, prioridades e ângulos congelados.
- `local_validation.csv`: simulação ideal e com três perfis de ruído.
- `config.json`: backend e localização externa da chave.

A chave é lida de um arquivo `apikey.json` fora do repositório, configurada no piloto.
Também aceita `IBM_QUANTUM_API_KEY` e `IBM_QUANTUM_INSTANCE`. Não copie a chave
para o código. Se necessário, preencha `instance` com o CRN da instância.

Para enviar este piloto de quatro qubits:

```powershell
..\.venv_qiskit\Scripts\python.exe ibm_run.py submit --out results/ibm_pilot4
```

Esse comando consome cota IBM: 4096 shots. O ID é salvo em `job.json`.
Para recuperar posteriormente, sem nova submissão:

```powershell
..\.venv_qiskit\Scripts\python.exe ibm_run.py collect --out results/ibm_pilot4
```

Uma trava exclusiva evita submissões duplicadas. Se ocorrer erro de rede entre
envio e gravação do ID, confira o painel IBM antes de alterar a trava.

Para reproduzir a preparação e validação em outro diretório:

```powershell
..\.venv_qiskit\Scripts\python.exe ibm_run.py prepare --pilot-four --out results/new_pilot4
..\.venv_qiskit\Scripts\python.exe ibm_run.py validate --out results/new_pilot4
```

O comando sem `--pilot-four` prepara os seis circuitos de seis qubits da seleção
inicial. O piloto de quatro qubits é um teste de recursos adicional, fora das
conclusões estatísticas da campanha principal.

## Metodologia e dados

600 trajetórias / 1800 snapshots; 50 sementes por geometria/tamanho. Baselines:
reutilização, atualização local, multistart, SA, enumeração e SDP no subconjunto.
108 verificações independentes com MILP. Bateria QAOA: três primeiras sementes de
cada geometria/tamanho, p=1/2/3, standard/warm. Treinamento apenas na janela inicial.
16 reotimizações de alvo são marcadas separadamente.

Ruído: 48 circuitos QAOA e 16 controles p=0, cinco perfis, 2048 shots. São 288
execuções e 32 skips por insuficiência de qubits do FakeJakarta. Contagens brutas,
snapshots, topologia, profundidade e portas estão arquivados. Tempos de simulação
não são tempos de QPU.

Wilcoxon pareado, Holm, bootstrap, rank-biserial, teste t e Shapiro são fornecidos.
Os testes quânticos usam trajetórias como unidade amostral, não shots independentes
como se fossem cenários. Reportam-se resultados brutos e com refinamento comum.

A função de interferência é um proxy físico. O ótimo desse proxy pode perder
prazos; vazão, latência, energia e sucesso crítico estão separados nos CSVs.
Nenhum resultado representa prova de vantagem quântica ou limiar de qubits.
