# EXP-02 — Validação física da seleção de circuitos ciente da calibração (C3) — IBM Quantum

Rótulos: [HW] hardware IBM; [SIM-R] simulação ruidosa com calibração real; [COMP] métricas de compilação; [CLÁSS] referência clássica.

## 1. Resumo

Uma campanha (D1) foi executada em `ibm_fez` (Heron r2, 156 qubits) em 2026-12-14. Ela usou 118 s de QPU dos 600 s da quota Open Plan (482 s restantes; 80% da quota preservada). Foi um job SamplerV2 com 401 PUBs: 391 circuitos físicos distintos e 10 circuitos de calibração de leitura.

- **[HW] Seleção vs layout antigo (H_A, aceita).** A seleção ciente da calibração (braço C, ESP sobre candidatos CZ) supera o circuito R1 reexecutado com seu layout fixo (prefixo q0–q7):
  - F médio 0,868 vs 0,616;
  - diferença +0,253, IC95% [0,199; 0,304];
  - 20/20 instâncias;
  - p_Holm = 1×10⁻⁵.
- **[HW] Seleção vs Qiskit padrão (H_B, predição refutada).** Contra o compilador padrão do Qiskit (o3, CZ, alvo do dia), C também ganha:
  - +0,047, IC95% [0,027; 0,067];
  - 17/20 instâncias;
  - p_Holm = 5×10⁻⁴.

  O pré-registro previa empate. A predição foi refutada no sentido favorável a C3, e isso é declarado como tal.
- **[HW] Portas fracionárias no compilador padrão (H_C).** Elas melhoram o compilador padrão: Bf − B = +0,036, IC95% [0,016; 0,054], p_Holm = 0,004.
- **[HW] Seleção dentro do conjunto fracionário (H_D, não significativa).** A seleção por ESP acrescenta pouco: D − Bf = +0,014, IC95% [0,002; 0,028], p_Holm = 0,27. Em 33/80 circuitos as duas estratégias escolheram o mesmo circuito físico.
- **[HW] Duração vs ESP (H_E, empate).** E − D = +0,001, p_Holm = 0,44. Em 51/80 circuitos os dois critérios coincidem.
- **[HW] Leitura conjunta.** C ≈ Bf ≈ D ≈ E: comparações exploratórias com |ΔF| ≤ 0,013, nenhuma significativa. Há duas rotas de ganho equivalentes:
  - selecionar entre candidatos CZ com a calibração do dia; ou
  - usar RZZ fracionária com o compilador padrão.

  Combinar as duas não trouxe ganho adicional detectável com n = 20.
- **[HW] O ganho de qualidade da distribuição não chega à solução final refinada.** Com refino clássico local, p_quality5 refinado fica entre 0,755 e 0,762 em todos os braços, inclusive o A. Isso equivale à distribuição ideal (0,757). Em 6–8 qubits, 1024 shots e o refino local tornam o ruído irrelevante para a solução entregue. Esse limite precisa constar no artigo.
- **[HW] E1, réplica congelada.** Os mesmos 120 circuitos ISA de R1 (2026-11-09) perderam F = 0,035 em 35 dias: 0,751 → 0,716, p = 2×10⁻⁶ em 20 instâncias. O layout fixo envelheceu, o que é a motivação direta de C3.

## 2. Credencial, quota e orçamento

- **Credencial.** `apikey.json` é lida apenas em memória (`exp02_ibm/ibm_account.py`):
  - a chave nunca foi impressa nem gravada;
  - `sanitize()` remove a chave de qualquer mensagem de erro;
  - o identificador da instância é registrado só como `sha256:…`.

  `apikey.json` está em `.gitignore` (linha 4), não está rastreado e não aparece no histórico do Git; isso foi verificado antes de qualquer job.
- **Conta.** Instância `open-instance`, plano `open`, preço `free`. A janela de uso informada pela API é móvel (28 dias). O consumo de D1 deixa de contar a partir de ~2027-01-11T13:00Z.

| Item | Segundos |
|---|---|
| Quota (limite da janela) | 600 |
| Consumido antes de D1 | 0 |
| Teto total planejado (pedido) | 400 |
| Teto da data 1 (E1 50 + E2 100 + E3 100) | 250 |
| Estimativa D1 (0,2917 s/unidade × 431 unidades) | 125,7 |
| Estimativa D1 com margem de 30% | 163,4 |
| Aprovado na submissão (`--approved-qpu-seconds`) | 250 |
| **Consumido por D1 (`job.usage()` / API de uso)** | **118** |
| Restante após D1 | 482 (80,3% da quota) |
| Teto da data 2 (E4) | 150 |
| Estimativa D2 (subconjunto, ver §7) | ≈ 70 (≈ 90 com margem; definida no `plan`) |

As travas implementadas em `campaign.py gate()` recusam a submissão em qualquer destes casos:
- estimativa com margem acima do valor aprovado;
- teto da data excedido;
- planejado acumulado acima de 400 s;
- job pendente na conta;
- quota indeterminável;
- saldo restante abaixo de 20% da quota.

`submit` também recusa se a calibração mudou entre o `plan` e o `submit`. Não existe ressubmissão automática. Os scripts antigos que submetem rodadas automaticamente (`effectiveness_study/hardware.py watch`) não foram usados.

## 3. Recuperação histórica (zero QPU)

- Os 7 jobs antigos (pilot, round1, round2, pilot4 e R1 expandido, de 2026-11-07 a 2026-11-09) retornam `RuntimeJobNotFound` para esta conta. Os dados de contagem antigos vêm dos arquivos locais já versionados. **Nenhum dado histórico ausente foi substituído por dado atual.**
- A calibração em vigor no momento de execução de cada job foi recuperada com `IBMBackend.properties(datetime=…)` (`historical/ibm_fez_properties_at_execution_<job>.json`; resumo em `historical/historical_calibration_summary.json`).
- **Proveniência de R1** (`provenance_r1.py`, `historical/r1_submission_vs_execution.{json,csv}`):

  | | Submissão | Execução |
  |---|---|---|
  | Calibração | 2026-11-08 18:15 BRT | 2026-11-09 07:19 BRT |
  | Qubits inoperantes | 72, 148 | 72, 148, **149** |
  | Erro de leitura médio q0–q7 | 0,0146 | 0,0143 |
  | Log ESP médio (120 circuitos executados) | −0,2887 | −0,2997 (pior em 68% dos circuitos) |

  Nenhum circuito executado usou elemento inoperante. Resultado: a calibração que guiou as decisões de R1 não era a calibração em vigor na execução. A diferença foi pequena, mas sistemática.

## 4. Desenho de D1 (pré-registrado)

`preregistration.json` foi escrito às 2026-12-14T12:49:54Z e não foi editado depois da submissão (12:57:28Z). `preregistration_D2_addendum.json` foi escrito depois da submissão de D1, mas antes de qualquer leitura dos resultados.

- **Circuitos lógicos.** Os 80 circuitos de R1 com p ≥ 1, com ângulos idênticos aos de R1:
  - 10 instâncias de offloading × 8 qubits;
  - 10 instâncias de canais × 6 qubits;
  - ansatz padrão e warm-start; p = 1, 2.

  Somam-se os 40 circuitos p = 0 de R1 (E1).
- **Braços**, todos compilados contra a calibração do dia sem elementos inoperantes:
  - A = circuito ISA de R1 como executado;
  - B = Qiskit o3 CZ;
  - Bf = Qiskit o3 com RZZ fracionária;
  - C = máximo log ESP sobre os candidatos CZ (regra C3 congelada);
  - D = máximo log ESP sobre todo o pool;
  - E = menor duração sobre todo o pool.

  O pool tem 48 candidatos por circuito lógico. Só os escolhidos foram executados (a Fig. `fig_exp02_resources_D1` mostra o pool, apenas compilado, em cinza).
- **Execução.**
  - 1024 shots, a mesma configuração de R1, o que permite comparar E1 diretamente. O erro-padrão pareado sobre 80 circuitos é ≈ 0,002–0,003, abaixo das diferenças simuladas entre braços.
  - Sem DD e sem twirling, para manter as portas fracionárias válidas em todos os braços.
  - Ordem aleatória (semente 9800001).
  - Circuitos fisicamente idênticos (mesmo OpenQASM 3) foram executados uma única vez e compartilhados entre braços.
  - REM tensorizado com 10 circuitos de calibração (todos 0, todos 1, 8 estados-produto aleatórios; 4096 shots) no mesmo job: 39 qubits, erro de leitura médio 1,23%.
- **Verificações antes da submissão:**
  - 0 violações de ISA no alvo ao vivo;
  - 0 braços usando elementos inoperantes;
  - 391 circuitos únicos (129 entradas compartilhadas).
- **Métricas.**
  - Primária: F = Σ p_ideal·p_hw / Σ p_ideal², estimador não viesado por shots.
  - Secundárias: p_quality5, p_quality5 refinado, TV (viesada para cima com shots finitos) e as versões com REM.
  - Unidade: média por instância (n = 20). Testes: Wilcoxon pareado bilateral, Holm sobre H_A–H_E, IC bootstrap com 10 000 reamostras.

## 5. Resultados de D1 [HW]

Job `dcfufdvamn1s73athiag`. Criado 12:57:28Z, em execução 12:57:29Z, concluído 12:59:39Z. Calibração em vigor: `last_update` 2026-12-14 09:19:49 BRT, a mesma do planejamento e da submissão.

**Médias por braço (20 instâncias):**

| Braço | F bruto | F com REM | p_quality5 bruto | p_quality5 refinado | TV bruta |
|---|---|---|---|---|---|
| ideal | 1 | — | 0,311 | 0,757 | 0 |
| A (layout R1) | 0,616 | 0,687 | 0,163 | 0,758 | 0,355 |
| B (Qiskit o3, CZ) | 0,821 | 0,848 | 0,242 | 0,762 | 0,191 |
| Bf (Qiskit o3, frac.) | 0,857 | 0,887 | 0,260 | 0,759 | 0,166 |
| C (ESP, CZ) | 0,868 | 0,900 | 0,260 | 0,761 | 0,155 |
| D (ESP, frac.) | 0,871 | 0,902 | 0,263 | 0,755 | 0,157 |
| E (duração, frac.) | 0,872 | 0,904 | 0,264 | 0,757 | 0,151 |

**Testes pré-registrados (F bruto; Holm sobre 5 hipóteses).** Os resultados com REM seguem a mesma direção e significância (`runs/D1/analysis/tests.csv`).

| H | Comparação | ΔF | IC95% | V/E/D | p_Holm | Decisão |
|---|---|---|---|---|---|---|
| H_A | C − A | +0,253 | [0,199; 0,304] | 20/0/0 | 1,0×10⁻⁵ | aceita |
| H_B | C − B | +0,047 | [0,027; 0,067] | 17/0/3 | 5,3×10⁻⁴ | predição de empate refutada (C melhor) |
| H_C | Bf − B | +0,036 | [0,016; 0,054] | 17/0/3 | 3,6×10⁻³ | fracionária melhora o padrão |
| H_D | D − Bf | +0,014 | [0,002; 0,028] | 9/6/5 | 0,27 | não significativa |
| H_E | E − D | +0,001 | [−0,004; 0,007] | 9/6/5 | 0,44 | empate |

V/E/D = vitórias/empates/derrotas do primeiro braço. Empates ocorrem quando os dois braços escolheram o mesmo circuito físico nos 4 circuitos da instância.

- **Por problema** (exploratório). O ganho de C sobre A é maior em canais (6 qubits, 0,476 → 0,834) do que em offloading (8 qubits, 0,755 → 0,902). Nos dois problemas, a ordem B < Bf ≈ C ≈ D ≈ E se mantém.
- **p_quality5 bruto.** Mesma direção em H_A, H_B e H_C (todas com p_Holm ≤ 0,002). Em H_D e H_E, p_Holm = 1.
- **p_quality5 refinado.** Nenhuma diferença (todas com p_Holm ≥ 0,13). A diferença D − Bf é levemente negativa: −0,004, IC [−0,008; −0,0004], p_Holm = 0,15.

## 6. Análises exploratórias (não pré-registradas)

- **C vs Bf, D vs C, E vs C (F bruto):** +0,011 (p = 0,33), +0,003 (p = 0,52), +0,004 (p = 0,41). Nenhuma é significativa.
- **Os proxies de seleção ordenam os circuitos como o hardware?** (`proxy_check.py`; `runs/D1/analysis/proxy_vs_hw*.json`). Correlação de Spearman dentro de cada circuito lógico, entre o proxy (calibração do planejamento) e o F em hardware:

  | Proxy | Com braço A: ρ mediano | Com braço A: fração ρ>0 | Sem braço A: ρ mediano | Sem braço A: fração ρ>0 | Escolha do proxy = melhor em HW (sem A) | Arrependimento médio em F (sem A) |
  |---|---|---|---|---|---|---|
  | log ESP | 0,80 | 0,99 | 0,50 | 0,75 | 33/76 | 0,021 |
  | duração | 0,82 | 0,98 | 0,67 | 0,79 | 32/76 | 0,020 |
  | nº portas 2q | 0,82 | 0,99 | 0,63 | 0,72 | 30/74 | 0,027 |
  | profundidade 2q | 0,82 | 0,98 | 0,67 | 0,80 | 31/74 | 0,020 |

  Conclusão: os proxies baseados em calibração ordenam corretamente os circuitos (ρ > 0 em 75–80% dos circuitos lógicos, mesmo sem o braço A). Porém, o log ESP **não** é melhor que duração ou profundidade 2q como ordenador entre candidatos já otimizados. A contribuição C3 fica sustentada pela seleção baseada no dia/calibração. A superioridade específica do ESP sobre proxies estruturais não fica sustentada.

## 7. Simulação × hardware [SIM-R]

Simulação por matriz densidade de cada um dos 383 circuitos físicos executados (`analyze.py --simulate`), sem falhas, com a calibração em vigor na execução (`properties(datetime=running)`). Dois mundos de ruído:
- **calibração bruta:** erros do snapshot;
- **calibração ajustada:** parâmetros de `nisq_analysis/results/v3/noise_fit.json`, ajustados antes a dados de R1.

| Braço | F hardware | F sim. bruta | F sim. ajustada |
|---|---|---|---|
| A | 0,616 | 0,788 | 0,633 |
| B | 0,821 | 0,894 | 0,723 |
| Bf | 0,857 | 0,917 | 0,804 |
| C | 0,868 | 0,904 | 0,800 |
| D | 0,871 | 0,915 | 0,803 |
| E | 0,872 | 0,910 | 0,792 |

| Diferença (média sobre circuitos lógicos) | Hardware | Sim. bruta | Sim. ajustada |
|---|---|---|---|
| C − A | +0,253 | +0,116 | +0,166 |
| C − B | +0,047 | +0,010 | +0,077 |
| Bf − B | +0,036 | +0,024 | +0,081 |
| D − Bf | +0,014 | −0,003 | −0,001 |
| E − D | +0,001 | −0,005 | −0,011 |

- **Ordenação.** As duas simulações ordenam bem os circuitos:
  - ρ de Spearman global de 0,88 (bruta) e 0,84 (ajustada);
  - ρ mediano dentro de cada circuito lógico de 0,70 e 0,80;
  - ρ > 0 em 99% e 100% dos circuitos lógicos.
- **Nível.** Nenhuma das duas acerta o nível de F:
  - a bruta superestima F (hardware − simulação = −0,077 em média);
  - a ajustada subestima F nos braços otimizados (+0,064). Ela foi ajustada a R1, que rodou no prefixo q0–q7; por isso acerta o braço A (0,633 vs 0,616), mas não as regiões do chip escolhidas pelos braços otimizados.
- **Sentido dos ganhos.** Os dois mundos acertam o sinal de C − A e de Bf − B, mas erram a magnitude:
  - a bruta subestima o ganho de reselecionar o layout (C − A) por um fator de ~2;
  - a ajustada exagera os ganhos sobre B.

  Conclusão: a simulação com calibração serve para **ordenar** candidatos (o uso que C3 faz dela), mas não para prever o **nível** de qualidade em hardware. As afirmações quantitativas de C3 no artigo devem vir de [HW], com [SIM-R] como apoio.

## 8. Replicação em outra data (E4, D2) — pendente

Não há replicação multidia nesta entrega: D1 foi executado em 2026-12-14 e `campaign.py submit --tag D2` recusa a execução na mesma data UTC de D1.

**Desenho, fixado antes da leitura dos resultados de D1** (`preregistration_D2_addendum.json`):
- as 5 primeiras instâncias de offloading e as 5 primeiras de canais, por nome;
- 40 circuitos lógicos e os 6 braços reselecionados com a calibração da data 2;
- dois braços "stale" (`C_esp_cz_staleD1`, `D_esp_frac_staleD1`), que reexecutam sem mudança os circuitos físicos escolhidos em D1;
- teto de 150 s.

**Comando a executar manualmente em outra data:**

```
cd drone_qaoa_exp
set RAYON_NUM_THREADS=1
..\Drones\.venv_qiskit\Scripts\python.exe exp02_ibm\campaign.py status
..\Drones\.venv_qiskit\Scripts\python.exe exp02_ibm\campaign.py plan --tag D2 --workers 2
..\Drones\.venv_qiskit\Scripts\python.exe exp02_ibm\campaign.py submit --tag D2 --approved-qpu-seconds 150
..\Drones\.venv_qiskit\Scripts\python.exe exp02_ibm\campaign.py collect --tag D2
..\Drones\.venv_qiskit\Scripts\python.exe exp02_ibm\analyze.py --tag D2
..\Drones\.venv_qiskit\Scripts\python.exe exp02_ibm\analyze.py --tag D2 --simulate
..\Drones\.venv_qiskit\Scripts\python.exe exp02_ibm\proxy_check.py --tag D2
..\Drones\.venv_qiskit\Scripts\python.exe exp02_ibm\figures.py --tags D1 D2
```

O `plan` deve ser rodado no mesmo dia do `submit`: o `submit` recusa se a calibração mudou desde o `plan`.

**Ensaio sem QPU, em 2026-12-14** (`runs/_dryrun_D2_20261214/`, `logs/plan_D2_dryrun_20261214.log`). O `plan --tag D2` rodou de ponta a ponta para validar o código de replicação:
- 40 circuitos lógicos e 8 braços (incluindo os 2 stale);
- 196 circuitos únicos;
- 0 violações de ISA;
- nenhum circuito stale em elemento inoperante;
- estimativa de 68,8 s (89,5 s com margem; teto de 150 s);
- compilação em 210 s com 1 worker.

A calibração já havia mudado desde D1 (`last_update` 09:53:04 BRT, contra 09:19:49 BRT). O ensaio foi movido para fora de `runs/D2`: o plano real será gerado de novo na data 2, com a calibração daquele dia, e não será submetido o plano do ensaio.

**Orçamento previsto para D2:**
- saldo atual de 482 s;
- após D2 (~65–90 s), sobram ~390–415 s, acima da reserva de 20% (120 s);
- planejado acumulado: 163,4 + 89,5 = 252,9 s, abaixo do teto de 400 s.

## 9. Desvios, correções e ameaças

1. **Erro de código na análise, corrigido sem alterar o método.** `analyze.py` falhou na primeira execução com `ValueError: assignment destination is read-only`: com o copy-on-write do pandas, `to_numpy()` retorna uma visão somente-leitura. A correção foi `to_numpy(copy=True)`. Testes, métricas e sementes não mudaram.
2. **Figura de proporções e réplica.**
   - A figura de layouts tinha títulos sobrepostos e foi refeita.
   - A figura de qualidade duplicava as linhas "ideal" (`per_instance.csv` já as contém): a média não mudava, mas o IC do ponto ideal ficava estreito demais. Corrigido.
   - O gráfico E1 mostra pontos em (1, 1): são os 20 circuitos p = 0 com ansatz padrão, cuja distribuição ideal é uniforme, o que dá F ≡ 1 por construção. Eles entram no teste E1 como empates (zero) e não mudam a direção do resultado.
3. **H_B.** A predição pré-registrada (empate) não se confirmou; o resultado foi favorável a C. Isso é reportado como refutação da predição, não como hipótese confirmada.
4. **Saturação do refino.** Em 6–8 qubits (64–256 estados), 1024 shots com refino local recuperam soluções de qualidade ideal em qualquer braço. A vantagem de C3 é medida na fidelidade da distribuição, não na qualidade final da decisão. Não se deve extrapolar para tamanhos maiores sem evidência.
5. **Um único dia, um único backend.** As conclusões de D1 valem para ibm_fez em 2026-12-14. A replicação D2 está pendente.
6. **A como controle.** O braço A combina dois fatores: o layout antigo e a calibração antiga usada na época (E1 mostra que o mesmo circuito perdeu 0,035 de F). O ganho C − A mede "recompilar com a calibração do dia" contra "reusar o circuito antigo", que é exatamente a decisão operacional de C3.

## 10. Arquivos

| Arquivo | Conteúdo |
|---|---|
| `ibm_account.py`, `probe_account.py` | acesso à conta (somente em memória) e sondagem somente-leitura |
| `account/probe_*.json` | instâncias, uso, backends e jobs (identificadores redigidos) |
| `fetch_historical_calibration.py`, `historical/` | calibrações históricas e proveniência de R1 |
| `campaign.py` | `plan`, `submit`, `collect`, `status`; orçamento e travas |
| `budget_ledger.json` | razão de consumo (planejado e consumido) |
| `preregistration.json`, `preregistration_D2_addendum.json` | pré-registro |
| `runs/D1/` | plano, circuitos (QPY e QASM3), pools, calibrações (planejamento, submissão, execução), job, contagens, métricas do job, status |
| `runs/D1/analysis/` | `per_circuit.csv`, `per_instance.csv`, `tests.csv`, `e1_vs_r1.csv`, `summary.json`, `sim_at_execution.csv`, `proxy_vs_hw*.{csv,json}` |
| `analyze.py`, `proxy_check.py`, `figures.py` | análise e figuras |
| `figures/` | figuras em PDF, PNG e SVG (lista na §11) |
| `logs/` | logs de planejamento, coleta, análise e simulação |

## 11. Figuras (12 exigidas)

| # | Exigida | Arquivo |
|---|---|---|
| 1–4 | mapa físico; erro de leitura; erro 2q por conexão; T1/T2 | `fig_exp02_device_D1` (4 painéis, escalas fixas) |
| 5–7 | layout original; layout Qiskit; layout proposto | `fig_exp02_layouts_D1` (A; B/Bf; C/D/E; somente circuitos executados) |
| 8 | convencional vs fracionário | `fig_exp02_frac2x2_D1` |
| 9 | ideal vs ruidosa vs hardware | `fig_exp02_sim_vs_hw_D1` |
| 10 | qualidade por estratégia | `fig_exp02_quality_D1` |
| 11 | portas, profundidade, duração | `fig_exp02_resources_D1` (pool apenas compilado em cinza) |
| 12 | variabilidade entre datas | `fig_exp02_dates` (CDFs de calibração R1 vs D1 e E1; D2 entra quando executado) |
