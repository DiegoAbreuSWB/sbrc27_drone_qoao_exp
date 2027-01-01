# Efetividade UAV: campanha ampliada

Gerado em 2026-11-09T16:39:00.162827+00:00.

## Escopo e critérios

Primário: solução viável a <=5% da referência certificada, orçamento 256 medições e probabilidade-alvo de 95%. A aceitação por coorte é descritiva, não uma garantia populacional. Qualidade de serviço é um diagnóstico separado: >=95% de prazos gerais e críticos. Esses limites de serviço são propostos, não validados com um operador real.

## Integração do offloading

20 casos novos, 16/32 tarefas, quatro subproblemas de oito bits por execução. Todos os métodos mantêm um incumbente viável. A viabilidade final inclui esse mecanismo clássico e não deve ser creditada à QPU. As distribuições novas desta integração são simuladas idealmente.

| method | cases | mean_improvement_pct | mean_full_gap_pct | mean_restricted_gap_pct | mean_failed_sampling_batches | all_final_schedules_feasible | within5pct_full_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Exact block | 20 | 8.66853 | 82.83036 | 6.14292 | 0.0 | True | 0 |
| Local block | 20 | 0.0 | 105.12724 | 19.78795 | 0.0 | True | 0 |
| QAOA standard | 20 | 8.41306 | 83.27986 | 6.41794 | 0.0 | True | 0 |
| QAOA standard + local | 20 | 8.66853 | 82.83036 | 6.14292 | 0.0 | True | 0 |
| QAOA warm | 20 | 8.23991 | 83.58858 | 6.62446 | 0.0 | True | 0 |
| QAOA warm + local | 20 | 8.66853 | 82.83036 | 6.14292 | 0.0 | True | 0 |
| Uniform | 20 | 8.53494 | 83.15532 | 6.38017 | 0.05 | True | 0 |
| Uniform + local | 20 | 8.66853 | 82.83036 | 6.14292 | 0.0 | True | 0 |
| Warm P0 | 20 | 7.53806 | 84.91846 | 7.50385 | 0.0 | True | 0 |
| Warm P0 + local | 20 | 8.66853 | 82.83036 | 6.14292 | 0.0 | True | 0 |

O oráculo que resolve EXATAMENTE a restrição de duas alternativas por tarefa ainda tem gap médio 74.001% frente ao modelo completo. Isso identifica uma limitação da seleção de opções, além de qualquer erro de amostragem quântica. Nenhum dos métodos atingiu o critério global de 5% nesta montagem.

Após o mesmo refinamento local, os resultados QAOA e controles coincidem nesta bateria. O resultado positivo local não comprova efetividade global do escalonador. Os testes pareados preservam os 20 pares de instâncias e corrigem Holm.

## Orçamentos nas medições físicas anteriores

| budget | QAOA | Uniform |
| --- | --- | --- |
| 16 | 0.437304 | 0.07978 |
| 32 | 0.679725 | 0.152467 |
| 64 | 0.893119 | 0.279273 |
| 128 | 0.987009 | 0.473896 |
| 256 | 0.99977 | 0.710468 |

Valores são probabilidades calculadas de contagens existentes sob o modelo de amostras IID. Não são novas réplicas físicas. O arquivo detalhado inclui intervalos por shots e probabilidades hipergeométricas para subamostrar o conjunto finito. Três instâncias e duas rodadas continuam sendo uma amostra pequena.

## Trajetórias longas e serviço

20 trajetórias novas, 400 janelas, movimento contínuo limitado. Eventos abruptos alteram sombra/interferência, sem teletransportar drones. 270/400 janelas não possuem sequer uma atribuição que atenda simultaneamente aos dois critérios de serviço. O ótimo do proxy atende ao critério em 93/400 janelas.

| ansatz | policy | refinement | rows | mean_batch_success | mean_service_batch_success | mean_expected_cost | mean_training_total_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| standard | P0 | local | 380 | 1.0 | 0.808333 | 29.066702 | 0.0 |
| standard | P0 | raw | 380 | 0.890683 | 0.851792 | 159.980501 | 0.0 |
| standard | always | local | 380 | 1.0 | 0.808333 | 29.409758 | 7.375825 |
| standard | always | raw | 380 | 0.999532 | 0.997935 | 77.361243 | 7.375825 |
| standard | drift20pct | local | 380 | 1.0 | 0.808333 | 29.456518 | 1.4862 |
| standard | drift20pct | raw | 380 | 0.999558 | 0.998661 | 73.616151 | 1.4862 |
| standard | frozen | local | 380 | 1.0 | 0.808333 | 29.489811 | 0.622036 |
| standard | frozen | raw | 380 | 0.99971 | 0.999106 | 88.279905 | 0.622036 |
| standard | periodic5 | local | 380 | 1.0 | 0.808333 | 29.457902 | 1.693698 |
| standard | periodic5 | raw | 380 | 0.999388 | 0.997572 | 83.514602 | 1.693698 |
| warm | P0 | local | 380 | 0.999992 | 0.808313 | 28.709607 | 0.0 |
| warm | P0 | raw | 380 | 0.806584 | 0.771954 | 77.08783 | 0.0 |
| warm | always | local | 380 | 0.994682 | 0.807889 | 28.818338 | 8.365449 |
| warm | always | raw | 380 | 0.890318 | 0.851208 | 42.540301 | 8.365449 |
| warm | drift20pct | local | 380 | 0.997744 | 0.808037 | 29.061124 | 1.644875 |
| warm | drift20pct | raw | 380 | 0.890482 | 0.83453 | 49.149764 | 1.644875 |
| warm | frozen | local | 380 | 0.997979 | 0.80798 | 28.871714 | 0.722572 |
| warm | frozen | raw | 380 | 0.88992 | 0.873095 | 64.171146 | 0.722572 |
| warm | periodic5 | local | 380 | 0.999159 | 0.807188 | 28.819987 | 1.844812 |
| warm | periodic5 | raw | 380 | 0.88866 | 0.860711 | 42.715613 | 1.844812 |

Treinamento acumulado até a última janela:
| ansatz | policy | mean_training_s |
| --- | --- | --- |
| standard | P0 | 0.0 |
| standard | always | 13.28043 |
| standard | drift20pct | 2.86804 |
| standard | frozen | 0.62204 |
| standard | periodic5 | 2.65083 |
| warm | P0 | 0.0 |
| warm | always | 14.88036 |
| warm | drift20pct | 3.0991 |
| warm | frozen | 0.72257 |
| warm | periodic5 | 2.83261 |

Testes usam médias por trajetória (20 unidades), não 400 janelas independentes. A simulação usa treinamento offline enumerativo de oito bits. Reutilização de um treinamento entre políticas é contabilizada por política, sem afirmar comparação de tempo operacional.

## Extensão e esparsificação

84 cenários novos, 8 a 64 enlaces. Ótimo certificado em 42 casos. Quando a referência não é ótima, só reportamos limites e comparação com soluções conhecidas.

Simulação quântica densa completa limitada a 16 qubits. Em 24/32/48/64 enlaces, o híbrido usa blocos de até oito qubits. A compilação de circuitos de 64 qubits mede recursos, não efetividade nem execução física.

A esparsificação remove pesos não negativos pequenos. O erro na função de custo é limitado pela soma dos pesos removidos, com verificações numéricas; esse limite não elimina a subotimalidade da heurística. Todas as soluções são avaliadas no objetivo ORIGINAL.

| links | depth_p | logical_pair_interactions | compiled_depth | two_qubit_gates |
| --- | --- | --- | --- | --- |
| 8 | 1 | 28 | 383 | 152 |
| 8 | 2 | 56 | 563 | 283 |
| 12 | 1 | 66 | 561 | 336 |
| 12 | 2 | 132 | 794 | 624 |
| 16 | 1 | 120 | 767 | 606 |
| 16 | 2 | 240 | 1096 | 1152 |
| 24 | 1 | 276 | 1756 | 1854 |
| 24 | 2 | 552 | 3227 | 3684 |
| 32 | 1 | 496 | 2873 | 3446 |
| 32 | 2 | 992 | 4820 | 6757 |
| 48 | 1 | 1128 | 5480 | 7515 |
| 48 | 2 | 2256 | 9604 | 14610 |
| 64 | 1 | 2016 | 7477 | 13737 |
| 64 | 2 | 4032 | 14177 | 26766 |

## Campanha física ampliada

{
  "1": {
    "job": {
      "job_id": "dbof02lt7fqc7387p6ag",
      "backend": "ibm_fez",
      "submitted_utc": "2026-11-08T21:56:28.325862+00:00",
      "shots_per_circuit": 1024,
      "circuits": 120,
      "options": {
        "max_execution_time": 180,
        "dynamical_decoupling": {
          "enable": false
        },
        "twirling": {
          "enable_gates": false,
          "enable_measure": false
        }
      }
    },
    "status": {
      "status": "DONE",
      "checked_utc": "2026-11-09T16:38:10.581459+00:00"
    }
  },
  "2": {
    "job": null,
    "status": null
  }
}

20 instâncias, 120 circuitos por rodada: standard/warm, p=0/1/2. Duas rodadas, 1024 shots por circuito, total planejado 245760 shots. A segunda rodada só é submetida após coletar a primeira e cumprir 10 minutos de separação. Mudança de calibração é observada por snapshots, não presumida.

O coletor preserva shots em ordem para medir blocos contíguos reais. Enquanto não houver COMPLETE.json da rodada, nenhum resultado local é apresentado como hardware. O piloto antigo de quatro qubits é separado desta campanha.

## Limitações e próximos critérios de avanço

Dados sintéticos, poucos tamanhos e poucas instâncias físicas. Tempos locais podem sofrer concorrência entre processos desta campanha; não são benchmark de vantagem. O treinamento por enumeração não escala. Duas rodadas não caracterizam a variabilidade entre dispositivos ou muitos dias.

A próxima mudança de algoritmo no offloading deve ampliar/reconstruir as opções do bairro e ser validada em sementes novas. Nos canais, o critério de serviço pode exigir admissão, potência, largura de banda ou escalonamento adicional, pois algumas janelas são fisicamente inviáveis com apenas dois canais.

## Rastreabilidade

C:\Users\diego\Desktop\PROJETOS DE DESENVOLVIMENTO\Drones\effectiveness_study

protocol.json e protocolos suplementares; resultados e traces CSV por caso; plano de circuitos, hashes, contagens, propriedades e ordens de execução; testes de condicionamento QUBO, estatísticas de ordem, continuidade de movimento e limite de esparsificação.