# Otimização Híbrida Clássico-Quântica em Redes UAV: QAOA Adaptativo para Offloading de Tarefas e Reconfiguração de Canais em Dispositivos NISQ

Artefato do artigo de mesmo título (SBRC 2027). Contém o código do pipeline TA-QAOA, os dados brutos das execuções no processador IBM `ibm_fez`, os pré-registros, os resultados e os scripts que refazem as análises e as figuras do artigo.

**Resumo do artigo.** Redes de veículos aéreos não tripulados (UAVs) precisam redecidir o offloading de tarefas e a alocação de canais a cada poucos segundos. Este trabalho investiga como adaptar o QAOA a esses problemas dinâmicos sob as restrições de representação, treino, conectividade e ruído dos dispositivos NISQ. O pipeline TA-QAOA combina (i) representação reduzida guiada por programação linear, (ii) reutilização temporal de parâmetros controlada por um indicador de mudança e (iii) seleção de circuito e layout ciente da calibração, avaliados com treino por amostras, referências clássicas fortes e estatística pré-registrada. Em sete cenários dinâmicos, reutilizar os parâmetros elimina de 92% a 95% do treino on-line e é não-inferior a re-treinar em toda janela, embora o gatilho de mudança não acrescente qualidade em relação a congelá-los. Em um processador IBM Heron, a recompilação ciente de calibração eleva a sobreposição com a distribuição ideal de 0,62 (layout reutilizado) para 0,87, 0,05 acima do compilador padrão do Qiskit. Solvers clássicos exatos ainda resolvem em segundos todas as instâncias que cabem no hardware atual, mesmo com restrições heterogêneas no offloading; o trabalho quantifica por quê e delimita onde heurísticas quânticas podem se tornar relevantes.

# Estrutura do readme.md

1. [Selos Considerados](#selos-considerados)
2. [Informações básicas](#informações-básicas)
3. [Dependências](#dependências)
4. [Preocupações com segurança](#preocupações-com-segurança)
5. [Instalação](#instalação)
6. [Teste mínimo](#teste-mínimo)
7. [Experimentos](#experimentos), com uma subseção por reivindicação
8. [LICENSE](#license)

Organização do repositório:

| Pasta ou arquivo | Conteúdo | Reivindicação |
|---|---|---|
| `reproduzir.py` | Ponto de entrada único: testes, análises, figuras e conferência dos números | todas |
| `qaoa_core/` | Núcleo do QAOA: problema, simulador, treino por amostras, métricas e estatística | todas |
| `representation_study/` | Representação do offloading guiada por programação linear | #1 |
| `exp03_offloading/` | Offloading heterogêneo e decomposição em blocos | #1 |
| `exp01_temporal/` | Transferência temporal de parâmetros em sete cenários dinâmicos | #2 |
| `exp02_ibm/` | Campanha D1 no `ibm_fez` (14/12/2026): contagens, calibrações e análise | #3 |
| `nisq_analysis/` | Mapas de erro, compilação ciente de calibração e estudo de escala | #3 e #4 |
| `classical_benchmark/` | Solvers clássicos exatos e heurísticos | #5 |
| `effectiveness_study/`, `ibm_quantum/` | Campanhas de 08 e 09/11/2026 no `ibm_fez` e código compartilhado | #3 |
| `experiments/quantum_baselines/` | LR-QAOA, CVaR, RQAOA e outros baselines quânticos | apoio |
| `noise_mitigation/` | Desacoplamento dinâmico, twirling, ZNE e mitigação de leitura | apoio |
| `complexity_study/`, `uav_channel_reconfiguration/` | Modelos de offloading e de canais, importados pelos demais estudos | apoio |
| `temporal_adaptive/`, `ablation/`, `analysis/`, `ibm_campaign/` | Estudo inicial de C2, ablação, estatísticas e planos de campanha | apoio |
| `figuras_artigo/` | Script e arquivos das quatro figuras do artigo | #2, #3 e #4 |
| `tests/` | Testes do núcleo; os demais ficam na pasta de cada estudo | — |

Cada estudo traz um `REPORT.md` ou `README.md` com método e resultados. Esses relatórios foram escritos durante a pesquisa e podem citar documentos internos que não fazem parte do artefato.

# Selos Considerados

Os selos considerados são: Disponíveis, Funcionais, Sustentáveis e Experimentos Reprodutíveis.

# Informações básicas

| Item | Requisito |
|---|---|
| Sistema operacional | Testado no Windows 11. As dependências também têm pacotes binários para Linux e macOS, mas a execução não foi testada neles |
| Python | 3.12 |
| Processador | 4 núcleos ou mais. Não usa GPU |
| Memória | 16 GB (máquina usada no artigo, com 16 núcleos lógicos) |
| Disco | Cerca de 1 GB: 0,5 GB de dependências e o restante do repositório |
| Rede | Só para clonar e instalar |
| Conta IBM Quantum | **Não é necessária.** As contagens medidas em hardware estão no repositório |

Todas as simulações rodam localmente. Os rótulos usados nos arquivos indicam a origem de cada número: `[HW]` hardware, `[SIM-ID]` simulação ideal, `[SIM-R]` simulação ruidosa, `[COMP]` somente compilação, `[CLÁSS]` solver clássico e `[PROJ]` projeção.

# Dependências

As versões exatas estão em [requirements-lock.txt](requirements-lock.txt). As principais são:

| Pacote | Versão | Uso |
|---|---|---|
| qiskit | 2.4.2 | Circuitos e compilação |
| qiskit-aer | 0.17.2 | Simulação ruidosa |
| qiskit-ibm-runtime | 0.47.0 | Leitura dos dados de hardware |
| ortools | 9.15.6755 | CP-SAT |
| highspy | 1.15.1 | MILP |
| cvxpy | 1.9.3 | Relaxação SDP |
| numpy, scipy, pandas | 2.5.0, 1.18.0, 3.1.1 | Cálculo e estatística |
| matplotlib | 3.11.2 | Figuras |

Não há conjuntos de dados externos: as instâncias são geradas por sementes fixas e os resultados estão versionados.

# Preocupações com segurança

A execução não oferece risco ao avaliador. Os comandos deste README não pedem privilégios de administrador, não acessam a rede depois da instalação e só gravam dentro da pasta do repositório.

Os scripts que submetem circuitos à IBM (`exp02_ibm/campaign.py`, `ibm_campaign/e1_e2.py`, `ibm_quantum/run_ibm.py` e `uav_channel_reconfiguration/ibm_run.py`) exigem uma credencial própria e consomem cota de QPU. Eles **não** fazem parte da avaliação. Nenhuma credencial está no repositório.

# Instalação

```bash
git clone https://github.com/DiegoAbreuSWB/sbrc27_drone_qoao_exp.git
cd sbrc27_drone_qoao_exp
```

Linux e macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
```

# Teste mínimo

```bash
python reproduzir.py teste-minimo
```

O comando testa o núcleo do QAOA e o modelo de canais e compara os resultados versionados com os números do artigo. Leva menos de 1 minuto. A saída termina com:

```
[OK] canais (...)
[OK] qaoa_core (...)
...
Todos os números conferem com o artigo.
```

Para executar as 12 suítes de teste, use `python reproduzir.py testes` (cerca de 2 minutos). Em caso de falha, a saída completa de cada etapa fica em `logs/reproducao/`.

# Experimentos

Há dois níveis de reprodução:

- **Análise (recomendado):** parte dos dados brutos versionados e refaz estatísticas, tabelas e figuras. Leva poucos minutos.
- **Execução completa:** refaz também as simulações. O tempo está indicado em cada reivindicação.

Para refazer todo o primeiro nível:

```bash
python reproduzir.py tudo
```

- **Tempo esperado:** de 2 a 5 minutos com 4 processos (`--jobs 4`, o padrão).
- **Recursos esperados:** cerca de 1 GB de RAM e menos de 100 MB adicionais de disco.
- **Resultado esperado:** todas as etapas com `[OK]` e a mensagem `Todos os números conferem com o artigo.`

Os comandos sobrescrevem os resultados versionados. Por isso, `git diff` mostra o que mudou: esperam-se diferenças apenas em datas, tempos, metadados das figuras e arredondamentos numéricos. `git restore .` desfaz as mudanças.

Ao chamar um script diretamente, sem `reproduzir.py`, defina antes `RAYON_NUM_THREADS=1` e `PYTHONUTF8=1`. Com várias threads, a compilação do Qiskit 2.4.2 não é determinística.

## Reivindicações #1: a seleção de alternativas guiada por LP reduz a perda no offloading

Com três alternativas por tarefa escolhidas pela relaxação linear, o ótimo restrito fica a 0,84% do ótimo completo, contra 34,4% do guloso ciente de prioridade. Com restrições heterogêneas, o TA-QAOA fica a 10,6% do ótimo, atrás do recozimento simulado (7,1%).

```bash
cd representation_study
python analyze_representation.py
cd ..
python exp03_offloading/run_local.py --profile standard --analyze-only
python reproduzir.py verificar
```

- **Tempo e recursos:** cerca de 1 minuto; menos de 1 GB de RAM.
- **Resultado esperado:** linhas `#1` com `[OK]`. Tabelas em `representation_study/results/full/analysis/` e `exp03_offloading/results/standard/analysis/`.
- **Execução reduzida:** `python exp03_offloading/run_local.py --profile smoke --workers 4`.
- **Execução completa:** apague `exp03_offloading/results/standard/tasks/` e rode o perfil `standard` sem `--analyze-only` (2 h 25 min com 4 processos).

## Reivindicações #2: reutilizar parâmetros elimina de 92% a 95% do treino on-line

O TA-QAOA é não inferior a re-treinar em toda janela, com margem de 10%, nas quatro combinações de problema e ansatz (Figura de C2).

```bash
python figuras_artigo/make_figures.py c2_exp01
python reproduzir.py verificar
```

- **Tempo e recursos:** menos de 1 minuto; menos de 1 GB de RAM.
- **Resultado esperado:** linhas `#2` com `[OK]` e `figuras_artigo/figures/fig_c2_exp01.pdf`.
- **Execução reduzida:** `python exp01_temporal/run_local.py --profile smoke --workers 4` (cerca de 3 minutos). Executa as simulações com poucas trajetórias; serve para ver o pipeline funcionando, não para testar a reivindicação.
- **Execução completa:** `python exp01_temporal/run_local.py --profile standard --workers 4` (cerca de 67 minutos). Os JSON brutos desse estudo somam 194 MB e não estão no repositório; a execução os gera de novo, com as mesmas sementes.

## Reivindicações #3: recompilar com a calibração do dia melhora a execução em hardware

Na campanha D1, a sobreposição *F* com a distribuição ideal sobe de 0,62 (layout reutilizado) para 0,87 (seletor ESP restrito a CZ), 0,047 acima do compilador padrão do Qiskit.

```bash
python exp02_ibm/analyze.py --tag D1
cd nisq_analysis
python analyze_c3.py
cd ..
python figuras_artigo/make_figures.py c3_hw mapa
python reproduzir.py verificar
```

- **Tempo e recursos:** cerca de 2 minutos; menos de 1 GB de RAM.
- **Resultado esperado:** linhas `#3` com `[OK]`; testes em `exp02_ibm/runs/D1/analysis/tests.csv`; figuras `fig_c3_hw.pdf` e `fig_mapa.pdf`.
- **Limite da reprodução:** a análise parte das contagens medidas em 14/12/2026. Uma nova execução em hardware encontraria outra calibração e daria outros valores.

## Reivindicações #4: redes de SWAP verdadeiras escalam melhor que o roteamento padrão

Com 64 enlaces e *p* = 1, a rede de SWAP usa 6.047 portas de 2 qubits, contra 10.428 do roteamento Sabre ciente de ruído, e o log₁₀ ESP é -10,9 contra -17,0.

```bash
cd nisq_analysis
python resource_scaling_v3.py
cd ..
python figuras_artigo/make_figures.py escala
python reproduzir.py verificar
```

- **Tempo e recursos:** cerca de 8 minutos, quase todo nos circuitos de 48 e 64 enlaces. Esta etapa não faz parte de `reproduzir.py tudo`.
- **Resultado esperado:** linhas `#4` com `[OK]` e `figuras_artigo/figures/fig_escala.pdf`.

## Reivindicações #5: solvers clássicos exatos resolvem todo o offloading avaliado em segundos

O MILP e o CP-SAT encontram o ótimo nas 20 instâncias de offloading em no máximo 0,15 s. O QUBO com duas alternativas fixas fica, em média, 74,0% acima do ótimo.

```bash
cd classical_benchmark
python analyze.py --mode full
cd ..
python reproduzir.py verificar
```

- **Tempo e recursos:** menos de 1 minuto; menos de 1 GB de RAM.
- **Resultado esperado:** linhas `#5` com `[OK]` e tabelas em `classical_benchmark/results/full/analysis/`.
- **Execução reduzida:** em `classical_benchmark/`, `python run_all.py --mode smoke`.

# LICENSE

O código e os dados deste artefato são distribuídos sob a licença MIT. O texto completo está em [LICENSE](LICENSE).
