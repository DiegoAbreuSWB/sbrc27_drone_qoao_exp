# Legendas sugeridas (português) — figuras de nisq_analysis/results/maps

Todas as figuras usam somente dados reais salvos no repositório. Backend: ibm_fez (IBM Heron r2, 156 qubits).
Rótulos: [HW] medido/reportado pelo hardware; [COMP] só compilação; [INF] inferência.

- **fig_A_topologia** — Topologia heavy-hex do ibm_fez com os IDs físicos dos 156 qubits. Em vermelho, os
  elementos inoperantes no snapshot S5 (last_update_date 08/11/2026 18:15:03 BRT, salvo na submissão da campanha
  ampliada R1, job dbof02lt7fqc7387p6ag): qubits 72 e 148 (erro sx = 1,0) e acoplador 32–33 (erro CZ = 1,0);
  os acopladores incidentes a 72/148 também são inutilizáveis. [HW, metadado de calibração]
- **fig_B_erro_leitura** — Erro de leitura por qubit (escala log), snapshot S5. [HW, metadado de calibração]
- **fig_C_erro_cz** — Erro de CZ por acoplador (escala log), snapshot S5; losangos marcam acopladores em que o
  RZZ fracionário é inoperante embora o CZ opere. [HW, metadado de calibração]
- **fig_D_t1_t2** — T1 e T2 por qubit na mesma escala linear (µs), snapshot S5. [HW, metadado de calibração]
- **fig_E_layouts_campanhas** — Qubits e acopladores efetivamente usados pelos circuitos ISA submetidos em cada
  campanha IBM: (a) HW-01 piloto (job dbnsec5t7fqc73ak5a4g, snapshot S1); (b,c) HW-02 replicação (jobs
  dbntbaoou4as73b550n0, dbntbbc4148s7391jddg, dbo2gak4148s7391rsg0, dbo2gb0ou4as73b5djcg; snapshots S2/S3),
  separada em 9 circuitos coupled_v2 (SBRC) e 12 circuitos de pares (surrogate IJNM); (d) HW-03 canais pilot4
  (job dbo80n0qtr0c73ae50ig, S4); (e) HW-04 campanha ampliada R1 (job dbof02lt7fqc7387p6ag, S5). Os painéis (a)
  e (c) mostram apenas o layout de material compartilhado com o IJNM; nenhum resultado deles deve ser usado no
  SBRC. [HW-layout]
- **fig_E_layouts_sbrc** — Igual à anterior, só com as campanhas próprias do SBRC (b, d, e).
- **fig_F_estrategias_compilacao** — Layouts escolhidos para os 120 circuitos congelados da ampliada R1: S0 é o
  layout executado (prefixo fixo 0..n−1); S1, S2 e S6 são recompilações offline do estudo v2 contra o snapshot
  S5 (acopladores recuperados por recompilação determinística conferida contra o CSV v2). [COMP]
- **fig_G_variabilidade_mapas / fig_G_variabilidade_distribuicoes** — Variação entre os 3 estados de calibração
  distintos obtidos ao deduplicar os 5 snapshots (K1 = S1≡S2, K2 = S3, K3 = S4≡S5). Os snapshots foram salvos na
  submissão e não necessariamente descrevem a calibração vigente na execução. [HW, metadados]
- **fig_H_linha_do_tempo** — Submissão, fila, execução e last_update_date do snapshot salvo para os 7 jobs (UTC e
  BRT = UTC−3). Todas as execuções cabem em ~33 h, em 3 janelas (J1 07/11 22:25 BRT; J2 08/11 04:32–04:50 BRT;
  J3 09/11 07:36–07:37 BRT); nenhum snapshot descreve J3. [HW, metadados]
