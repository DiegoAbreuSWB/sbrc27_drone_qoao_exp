# Análise física IBM: primeira rodada ampliada e piloto de quatro qubits

Análise independente do manuscrito; nenhum arquivo do artigo foi alterado. Nenhum novo job foi submetido por este script.

Rodada 1: 120 circuitos, 122.880 shots, 20 instâncias (dez por problema), uma rodada física. Finalizada em 09/11/2026 07:37:38 (São Paulo), com 35 s de uso QPU e 12.67 h de fila. Piloto separado: dois circuitos/4.096 shots. Segunda rodada ainda não submetida na coleta atual.

## Leitura principal dos resultados

1. O hardware entregou soluções úteis nos subproblemas pequenos: em standard p=2, todos os 40 blocos de 256 shots tiveram solução viável a até 5% do ótimo em cada cenário. Esses são blocos observados, não probabilidades projetadas.
2. Standard melhorou a probabilidade bruta por shot nas dez instâncias de cada problema: offloading 0,850% → 3,359% → 4,072%; canais 2,910% → 5,117% → 5,264%, para p=0/1/2. Nos testes secundários, p ajustado=0,015625 para p1 e p2 versus p0 em cada cenário.
3. O critério primário em blocos de 256 não teve comparações significativas após Holm (dez pares). Offloading standard passou de 30/40 para 39/40 e 40/40; canais standard já passou 40/40 no p0. Após busca local comum, todas as variantes e controles passaram 40/40.
4. Warm não é uniformemente beneficiado pelas camadas. Offloading: qualidade bruta por shot 39,717% → 45,234% → 43,994%, sem diferença ajustada significativa. Canais: 33,916% → 20,674% → 11,982%; em sete casos perde massa de qualidade, mas em três casos difíceis ganha cobertura. Por isso a média por shot cai enquanto os blocos de 256 melhoram de 33/40 para 38/40 e 39/40. Não é uma contradição: a agregação é por instância e a relação entre p e sucesso de lote é não linear.
5. Profundidade aumenta custo físico: canais standard exige 78 portas de dois qubits em p1 e 146 em p2, com pouco ganho bruto adicional. No mesmo p2, a qualidade standard por shot foi 12,184% ideal, 7,813% FakeFez e 5,264% IBM. A configuração p2 não deve ser declarada melhor em todos os objetivos.
6. No piloto separado de quatro qubits, a probabilidade de ótimo físico foi 27,393% standard e 11,572% warm. São 2.048 shots por circuito e uma só instância; não há p0 físico nesse piloto. O comportamento warm sob ruído deve ser interpretado como redistribuição, não como prova de benefício da decoerência.
7. Resultado defensável: efetividade de amostragem física em subproblemas pequenos, com sinal bruto claro contra standard p0 e sem ganho independente consistente após o refinamento comum. Não resolve a perda global do offloading nem assegura QoS.
8. A segunda rodada prevista não foi submetida: a repetibilidade temporal ampliada segue pendente. Nenhum manuscrito foi modificado.

## Resultado principal: blocos realmente medidos de 256 shots

| problem | ansatz | depth | refinement | budget | successful | blocks | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| channels | standard | 0 | local | 256 | 40 | 40 | 1.0 |
| channels | standard | 0 | raw | 256 | 40 | 40 | 1.0 |
| channels | standard | 1 | local | 256 | 40 | 40 | 1.0 |
| channels | standard | 1 | raw | 256 | 40 | 40 | 1.0 |
| channels | standard | 2 | local | 256 | 40 | 40 | 1.0 |
| channels | standard | 2 | raw | 256 | 40 | 40 | 1.0 |
| channels | warm | 0 | local | 256 | 40 | 40 | 1.0 |
| channels | warm | 0 | raw | 256 | 33 | 40 | 0.825 |
| channels | warm | 1 | local | 256 | 40 | 40 | 1.0 |
| channels | warm | 1 | raw | 256 | 38 | 40 | 0.95 |
| channels | warm | 2 | local | 256 | 40 | 40 | 1.0 |
| channels | warm | 2 | raw | 256 | 39 | 40 | 0.975 |
| offloading | standard | 0 | local | 256 | 40 | 40 | 1.0 |
| offloading | standard | 0 | raw | 256 | 30 | 40 | 0.75 |
| offloading | standard | 1 | local | 256 | 40 | 40 | 1.0 |
| offloading | standard | 1 | raw | 256 | 39 | 40 | 0.975 |
| offloading | standard | 2 | local | 256 | 40 | 40 | 1.0 |
| offloading | standard | 2 | raw | 256 | 40 | 40 | 1.0 |
| offloading | warm | 0 | local | 256 | 40 | 40 | 1.0 |
| offloading | warm | 0 | raw | 256 | 38 | 40 | 0.95 |
| offloading | warm | 1 | local | 256 | 40 | 40 | 1.0 |
| offloading | warm | 1 | raw | 256 | 39 | 40 | 0.975 |
| offloading | warm | 2 | local | 256 | 40 | 40 | 1.0 |
| offloading | warm | 2 | raw | 256 | 38 | 40 | 0.95 |

Cada linha contém 40 blocos, quatro por circuito/instância; não são 40 cenários independentes. Passar quatro blocos não estabelece taxa populacional de 95%. O mesmo critério de qualidade é aplicado a QAOA e controles.

| problem | ansatz | refinement | depth | metric | n_instances | difference | ci95_low | ci95_high | wins | ties | losses | wilcoxon_p | holm_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| offloading | standard | raw | 1 | success_fraction | 10 | 0.225 | 0.075 | 0.375 | 5 | 5 | 0 | 0.0625 | 0.5 |
| offloading | standard | raw | 2 | success_fraction | 10 | 0.25 | 0.1 | 0.425 | 5 | 5 | 0 | 0.0625 | 0.5 |
| offloading | warm | raw | 1 | success_fraction | 10 | 0.025 | 0.0 | 0.075 | 1 | 9 | 0 | 1.0 | 1.0 |
| offloading | warm | raw | 2 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| offloading | standard | local | 1 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| offloading | standard | local | 2 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| offloading | warm | local | 1 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| offloading | warm | local | 2 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| channels | standard | raw | 1 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| channels | standard | raw | 2 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| channels | warm | raw | 1 | success_fraction | 10 | 0.125 | 0.0 | 0.325 | 2 | 8 | 0 | 0.5 | 1.0 |
| channels | warm | raw | 2 | success_fraction | 10 | 0.15 | -0.05 | 0.4 | 2 | 7 | 1 | 0.5 | 1.0 |
| channels | standard | local | 1 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| channels | standard | local | 2 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| channels | warm | local | 1 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| channels | warm | local | 2 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |

Nenhuma comparação primária contra seu p=0 alcançou significância após Holm. Há saturação em canais standard e em todos os métodos refinados. Isso não prova equivalência nem ausência de efeito.

## Distribuição por shot: ideal, snapshot ruidoso e QPU

| problem | source | ansatz | depth | refinement | instances | p_quality5 | p_optimal | p_feasible | predicted_batch256 | expected_deadline_success | expected_critical_success |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| channels | FakeFez | standard | 0 | local | 10 | 0.65361 | 0.38945 | 1.0 | 1.0 | 0.84271 | 0.78701 |
| channels | FakeFez | standard | 0 | raw | 10 | 0.02783 | 0.0166 | 1.0 | 0.98887 | 0.70737 | 0.47886 |
| channels | FakeFez | standard | 1 | local | 10 | 0.63164 | 0.37285 | 1.0 | 1.0 | 0.84224 | 0.78535 |
| channels | FakeFez | standard | 1 | raw | 10 | 0.07256 | 0.04209 | 1.0 | 0.99995 | 0.75285 | 0.57441 |
| channels | FakeFez | standard | 2 | local | 10 | 0.64102 | 0.38213 | 1.0 | 1.0 | 0.84152 | 0.78301 |
| channels | FakeFez | standard | 2 | raw | 10 | 0.07812 | 0.04736 | 1.0 | 0.99986 | 0.75213 | 0.57251 |
| channels | FakeFez | warm | 0 | local | 10 | 0.72744 | 0.63018 | 1.0 | 0.99994 | 0.85967 | 0.79844 |
| channels | FakeFez | warm | 0 | raw | 10 | 0.3542 | 0.30098 | 1.0 | 0.84204 | 0.79992 | 0.66885 |
| channels | FakeFez | warm | 1 | local | 10 | 0.7248 | 0.61172 | 1.0 | 1.0 | 0.85534 | 0.79502 |
| channels | FakeFez | warm | 1 | raw | 10 | 0.33301 | 0.2918 | 1.0 | 0.94615 | 0.79924 | 0.66113 |
| channels | FakeFez | warm | 2 | local | 10 | 0.71514 | 0.58857 | 1.0 | 1.0 | 0.8494 | 0.79277 |
| channels | FakeFez | warm | 2 | raw | 10 | 0.2248 | 0.20947 | 1.0 | 0.95681 | 0.77233 | 0.61709 |
| channels | IBM | standard | 0 | local | 10 | 0.65566 | 0.39795 | 1.0 | 1.0 | 0.8423 | 0.78809 |
| channels | IBM | standard | 0 | raw | 10 | 0.0291 | 0.01885 | 1.0 | 0.99461 | 0.70602 | 0.47905 |
| channels | IBM | standard | 1 | local | 10 | 0.65098 | 0.37422 | 1.0 | 1.0 | 0.84232 | 0.78867 |
| channels | IBM | standard | 1 | raw | 10 | 0.05117 | 0.0293 | 1.0 | 0.99936 | 0.73405 | 0.53389 |
| channels | IBM | standard | 2 | local | 10 | 0.62744 | 0.36055 | 1.0 | 1.0 | 0.8436 | 0.78623 |
| channels | IBM | standard | 2 | raw | 10 | 0.05264 | 0.03164 | 1.0 | 0.99906 | 0.73322 | 0.53218 |
| channels | IBM | warm | 0 | local | 10 | 0.73076 | 0.62832 | 1.0 | 0.99999 | 0.85871 | 0.79834 |
| channels | IBM | warm | 0 | raw | 10 | 0.33916 | 0.29082 | 1.0 | 0.79357 | 0.79362 | 0.65308 |
| channels | IBM | warm | 1 | local | 10 | 0.71416 | 0.58506 | 1.0 | 1.0 | 0.85378 | 0.79521 |
| channels | IBM | warm | 1 | raw | 10 | 0.20674 | 0.17002 | 1.0 | 0.96119 | 0.77173 | 0.61323 |
| channels | IBM | warm | 2 | local | 10 | 0.72031 | 0.56279 | 1.0 | 1.0 | 0.84787 | 0.79365 |
| channels | IBM | warm | 2 | raw | 10 | 0.11982 | 0.10449 | 1.0 | 0.98466 | 0.743 | 0.56675 |
| channels | Ideal | standard | 0 | local | 10 | 0.65156 | 0.38594 | 1.0 | 1.0 | 0.84271 | 0.7875 |
| channels | Ideal | standard | 0 | raw | 10 | 0.02969 | 0.01719 | 1.0 | 0.99453 | 0.70599 | 0.47813 |
| channels | Ideal | standard | 1 | local | 10 | 0.62837 | 0.37104 | 1.0 | 1.0 | 0.84111 | 0.78068 |
| channels | Ideal | standard | 1 | raw | 10 | 0.09052 | 0.05327 | 1.0 | 1.0 | 0.77006 | 0.61109 |
| channels | Ideal | standard | 2 | local | 10 | 0.62228 | 0.36524 | 1.0 | 1.0 | 0.8414 | 0.78025 |
| channels | Ideal | standard | 2 | raw | 10 | 0.12184 | 0.07421 | 1.0 | 1.0 | 0.78477 | 0.64607 |
| channels | Ideal | warm | 0 | local | 10 | 0.72748 | 0.63197 | 1.0 | 0.99991 | 0.85964 | 0.79838 |
| channels | Ideal | warm | 0 | raw | 10 | 0.37369 | 0.3204 | 1.0 | 0.82966 | 0.80314 | 0.67558 |
| channels | Ideal | warm | 1 | local | 10 | 0.71485 | 0.61684 | 1.0 | 0.99983 | 0.8605 | 0.79751 |
| channels | Ideal | warm | 1 | raw | 10 | 0.50164 | 0.44317 | 1.0 | 0.89263 | 0.83928 | 0.74445 |
| channels | Ideal | warm | 2 | local | 10 | 0.70931 | 0.61455 | 1.0 | 0.99983 | 0.85454 | 0.79735 |
| channels | Ideal | warm | 2 | raw | 10 | 0.46204 | 0.43896 | 1.0 | 0.89326 | 0.82987 | 0.7321 |
| offloading | FakeFez | standard | 0 | local | 10 | 0.77715 | 0.68594 | 1.0 | 1.0 | nan | nan |
| offloading | FakeFez | standard | 0 | raw | 10 | 0.01016 | 0.00391 | 0.28408 | 0.79031 | nan | nan |
| offloading | FakeFez | standard | 1 | local | 10 | 0.76475 | 0.67695 | 1.0 | 1.0 | nan | nan |
| offloading | FakeFez | standard | 1 | raw | 10 | 0.03096 | 0.01689 | 0.66455 | 0.99238 | nan | nan |
| offloading | FakeFez | standard | 2 | local | 10 | 0.81367 | 0.72949 | 1.0 | 1.0 | nan | nan |
| offloading | FakeFez | standard | 2 | raw | 10 | 0.03779 | 0.02012 | 0.66943 | 0.96883 | nan | nan |
| offloading | FakeFez | warm | 0 | local | 10 | 0.89551 | 0.79922 | 1.0 | 1.0 | nan | nan |
| offloading | FakeFez | warm | 0 | raw | 10 | 0.39033 | 0.31699 | 0.68369 | 0.92213 | nan | nan |
| offloading | FakeFez | warm | 1 | local | 10 | 0.89375 | 0.79707 | 1.0 | 1.0 | nan | nan |
| offloading | FakeFez | warm | 1 | raw | 10 | 0.49922 | 0.40576 | 0.82979 | 0.97779 | nan | nan |
| offloading | FakeFez | warm | 2 | local | 10 | 0.89355 | 0.8 | 1.0 | 1.0 | nan | nan |
| offloading | FakeFez | warm | 2 | raw | 10 | 0.48174 | 0.3916 | 0.79092 | 0.95282 | nan | nan |
| offloading | IBM | standard | 0 | local | 10 | 0.77344 | 0.68408 | 1.0 | 1.0 | nan | nan |
| offloading | IBM | standard | 0 | raw | 10 | 0.0085 | 0.00322 | 0.28467 | 0.72596 | nan | nan |
| offloading | IBM | standard | 1 | local | 10 | 0.77002 | 0.68223 | 1.0 | 1.0 | nan | nan |
| offloading | IBM | standard | 1 | raw | 10 | 0.03359 | 0.01797 | 0.63447 | 0.98301 | nan | nan |
| offloading | IBM | standard | 2 | local | 10 | 0.81465 | 0.72373 | 1.0 | 1.0 | nan | nan |
| offloading | IBM | standard | 2 | raw | 10 | 0.04072 | 0.02275 | 0.65771 | 0.99152 | nan | nan |
| offloading | IBM | warm | 0 | local | 10 | 0.89619 | 0.79941 | 1.0 | 1.0 | nan | nan |
| offloading | IBM | warm | 0 | raw | 10 | 0.39717 | 0.325 | 0.68574 | 0.96328 | nan | nan |
| offloading | IBM | warm | 1 | local | 10 | 0.89248 | 0.79736 | 1.0 | 1.0 | nan | nan |
| offloading | IBM | warm | 1 | raw | 10 | 0.45234 | 0.36816 | 0.82178 | 0.97144 | nan | nan |
| offloading | IBM | warm | 2 | local | 10 | 0.89395 | 0.80107 | 1.0 | 1.0 | nan | nan |
| offloading | IBM | warm | 2 | raw | 10 | 0.43994 | 0.36133 | 0.79424 | 0.93938 | nan | nan |
| offloading | Ideal | standard | 0 | local | 10 | 0.77344 | 0.68281 | 1.0 | 1.0 | nan | nan |
| offloading | Ideal | standard | 0 | raw | 10 | 0.00898 | 0.00391 | 0.28203 | 0.77433 | nan | nan |
| offloading | Ideal | standard | 1 | local | 10 | 0.76521 | 0.67779 | 1.0 | 1.0 | nan | nan |
| offloading | Ideal | standard | 1 | raw | 10 | 0.0364 | 0.01775 | 0.71356 | 0.99203 | nan | nan |
| offloading | Ideal | standard | 2 | local | 10 | 0.82573 | 0.74475 | 1.0 | 1.0 | nan | nan |
| offloading | Ideal | standard | 2 | raw | 10 | 0.04656 | 0.02518 | 0.76591 | 0.99167 | nan | nan |
| offloading | Ideal | warm | 0 | local | 10 | 0.89556 | 0.79766 | 1.0 | 0.99999 | nan | nan |
| offloading | Ideal | warm | 0 | raw | 10 | 0.41843 | 0.34449 | 0.70248 | 0.91547 | nan | nan |
| offloading | Ideal | warm | 1 | local | 10 | 0.89585 | 0.79722 | 1.0 | 0.99976 | nan | nan |
| offloading | Ideal | warm | 1 | raw | 10 | 0.60278 | 0.49483 | 0.94201 | 0.92674 | nan | nan |
| offloading | Ideal | warm | 2 | local | 10 | 0.89743 | 0.79989 | 1.0 | 0.99753 | nan | nan |
| offloading | Ideal | warm | 2 | raw | 10 | 0.62881 | 0.51685 | 0.96263 | 0.91274 | nan | nan |

As probabilidades por shot e os orçamentos menores abaixo são análises secundárias/exploratórias. Os testes usam dez pares de instâncias; não tratam 10.240 shots como dez mil cenários. Holm é aplicado em famílias de oito comparações por problema e por métrica, sem reivindicação confirmatória conjunta entre métricas.

| problem | ansatz | refinement | depth | metric | n_instances | difference | ci95_low | ci95_high | wins | ties | losses | wilcoxon_p | holm_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| offloading | standard | raw | 1 | p_quality5 | 10 | 0.0251 | 0.01553 | 0.03721 | 10 | 0 | 0 | 0.00195 | 0.01562 |
| offloading | standard | raw | 2 | p_quality5 | 10 | 0.03223 | 0.01885 | 0.05029 | 10 | 0 | 0 | 0.00195 | 0.01562 |
| offloading | warm | raw | 1 | p_quality5 | 10 | 0.05518 | 0.00898 | 0.09443 | 9 | 0 | 1 | 0.04883 | 0.29297 |
| offloading | warm | raw | 2 | p_quality5 | 10 | 0.04277 | -0.02774 | 0.10088 | 7 | 0 | 3 | 0.23242 | 1.0 |
| offloading | standard | local | 1 | p_quality5 | 10 | -0.00342 | -0.03047 | 0.02275 | 3 | 3 | 4 | 0.8125 | 1.0 |
| offloading | standard | local | 2 | p_quality5 | 10 | 0.04121 | -0.00088 | 0.10381 | 5 | 3 | 2 | 0.21875 | 1.0 |
| offloading | warm | local | 1 | p_quality5 | 10 | -0.00371 | -0.01162 | 0.00586 | 2 | 3 | 5 | 0.375 | 1.0 |
| offloading | warm | local | 2 | p_quality5 | 10 | -0.00225 | -0.01553 | 0.01387 | 2 | 3 | 5 | 0.375 | 1.0 |
| channels | standard | raw | 1 | p_quality5 | 10 | 0.02207 | 0.01445 | 0.03047 | 10 | 0 | 0 | 0.00195 | 0.01562 |
| channels | standard | raw | 2 | p_quality5 | 10 | 0.02354 | 0.01572 | 0.03086 | 10 | 0 | 0 | 0.00195 | 0.01562 |
| channels | warm | raw | 1 | p_quality5 | 10 | -0.13242 | -0.19111 | -0.06836 | 3 | 0 | 7 | 0.02734 | 0.16406 |
| channels | warm | raw | 2 | p_quality5 | 10 | -0.21934 | -0.30957 | -0.11592 | 3 | 0 | 7 | 0.02734 | 0.16406 |
| channels | standard | local | 1 | p_quality5 | 10 | -0.00469 | -0.03408 | 0.02129 | 4 | 2 | 4 | 0.94531 | 1.0 |
| channels | standard | local | 2 | p_quality5 | 10 | -0.02822 | -0.05635 | -0.00371 | 2 | 2 | 6 | 0.07812 | 0.3125 |
| channels | warm | local | 1 | p_quality5 | 10 | -0.0166 | -0.05264 | 0.01914 | 2 | 2 | 6 | 0.25 | 0.75 |
| channels | warm | local | 2 | p_quality5 | 10 | -0.01045 | -0.1083 | 0.08467 | 3 | 2 | 5 | 0.94531 | 1.0 |

## Orçamento secundário de 16 shots

| problem | ansatz | depth | refinement | budget | successful | blocks | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| channels | standard | 0 | local | 16 | 639 | 640 | 0.99844 |
| channels | standard | 0 | raw | 16 | 235 | 640 | 0.36719 |
| channels | standard | 1 | local | 16 | 640 | 640 | 1.0 |
| channels | standard | 1 | raw | 16 | 341 | 640 | 0.53281 |
| channels | standard | 2 | local | 16 | 637 | 640 | 0.99531 |
| channels | standard | 2 | raw | 16 | 354 | 640 | 0.55312 |
| channels | warm | 0 | local | 16 | 599 | 640 | 0.93594 |
| channels | warm | 0 | raw | 16 | 454 | 640 | 0.70937 |
| channels | warm | 1 | local | 16 | 631 | 640 | 0.98594 |
| channels | warm | 1 | raw | 16 | 465 | 640 | 0.72656 |
| channels | warm | 2 | local | 16 | 640 | 640 | 1.0 |
| channels | warm | 2 | raw | 16 | 453 | 640 | 0.70781 |
| offloading | standard | 0 | local | 16 | 640 | 640 | 1.0 |
| offloading | standard | 0 | raw | 16 | 80 | 640 | 0.125 |
| offloading | standard | 1 | local | 16 | 640 | 640 | 1.0 |
| offloading | standard | 1 | raw | 16 | 239 | 640 | 0.37344 |
| offloading | standard | 2 | local | 16 | 640 | 640 | 1.0 |
| offloading | standard | 2 | raw | 16 | 283 | 640 | 0.44219 |
| offloading | warm | 0 | local | 16 | 619 | 640 | 0.96719 |
| offloading | warm | 0 | raw | 16 | 580 | 640 | 0.90625 |
| offloading | warm | 1 | local | 16 | 625 | 640 | 0.97656 |
| offloading | warm | 1 | raw | 16 | 580 | 640 | 0.90625 |
| offloading | warm | 2 | local | 16 | 629 | 640 | 0.98281 |
| offloading | warm | 2 | raw | 16 | 577 | 640 | 0.90156 |

| problem | ansatz | refinement | depth | metric | n_instances | difference | ci95_low | ci95_high | wins | ties | losses | wilcoxon_p | holm_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| offloading | standard | raw | 1 | success_fraction | 10 | 0.24844 | 0.19531 | 0.30312 | 10 | 0 | 0 | 0.00195 | 0.01562 |
| offloading | standard | raw | 2 | success_fraction | 10 | 0.31719 | 0.23125 | 0.42031 | 10 | 0 | 0 | 0.00195 | 0.01562 |
| offloading | warm | raw | 1 | success_fraction | 10 | 0.0 | -0.00469 | 0.00469 | 1 | 8 | 1 | 1.0 | 1.0 |
| offloading | warm | raw | 2 | success_fraction | 10 | -0.00469 | -0.01094 | 0.0 | 0 | 8 | 2 | 0.5 | 1.0 |
| offloading | standard | local | 1 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| offloading | standard | local | 2 | success_fraction | 10 | 0.0 | 0.0 | 0.0 | 0 | 10 | 0 | 1.0 | 1.0 |
| offloading | warm | local | 1 | success_fraction | 10 | 0.00937 | 0.0 | 0.02813 | 1 | 9 | 0 | 1.0 | 1.0 |
| offloading | warm | local | 2 | success_fraction | 10 | 0.01562 | 0.0 | 0.04688 | 1 | 9 | 0 | 1.0 | 1.0 |
| channels | standard | raw | 1 | success_fraction | 10 | 0.16562 | 0.10781 | 0.22344 | 9 | 1 | 0 | 0.00391 | 0.03125 |
| channels | standard | raw | 2 | success_fraction | 10 | 0.18594 | 0.12031 | 0.25 | 9 | 1 | 0 | 0.00391 | 0.03125 |
| channels | warm | raw | 1 | success_fraction | 10 | 0.01719 | -0.01562 | 0.05469 | 3 | 4 | 3 | 0.5 | 1.0 |
| channels | warm | raw | 2 | success_fraction | 10 | -0.00156 | -0.09375 | 0.10312 | 3 | 0 | 7 | 0.58203 | 1.0 |
| channels | standard | local | 1 | success_fraction | 10 | 0.00156 | 0.0 | 0.00469 | 1 | 9 | 0 | 1.0 | 1.0 |
| channels | standard | local | 2 | success_fraction | 10 | -0.00313 | -0.00937 | 0.0 | 0 | 9 | 1 | 1.0 | 1.0 |
| channels | warm | local | 1 | success_fraction | 10 | 0.05 | -0.00625 | 0.15 | 2 | 7 | 1 | 0.5 | 1.0 |
| channels | warm | local | 2 | success_fraction | 10 | 0.06406 | 0.0 | 0.17813 | 3 | 7 | 0 | 0.25 | 1.0 |

## Piloto separado de quatro qubits

| ansatz | source | p_optimal | p_optimal_refined | expected_cost | expected_refined_cost |
| --- | --- | --- | --- | --- | --- |
| standard | IBM | 0.27393 | 0.78809 | 3.72658 | 2.09893 |
| standard | Ideal p1 | 0.36519 | 0.71386 | 3.24939 | 2.18197 |
| standard | Analytical p0 | 0.125 | 0.875 | 4.80694 | 2.01189 |
| warm | IBM | 0.11572 | 0.44678 | 3.36202 | 2.36284 |
| warm | Ideal p1 | 0.04702 | 0.12934 | 2.89099 | 2.63675 |
| warm | Analytical p0 | 0.0162 | 0.3438 | 3.46098 | 2.4505 |

O piloto possui uma única instância e não executou controle p=0 físico: Analytical p0 é cálculo exato da distribuição inicial. Não usar comparações entre warm/standard ou o aumento de warm sob ruído como prova de contribuição quântica.

## Interpretação e limites

- Offloading: analisar efeito bruto contra standard p=0, mas comparar também com warm p=0 e com o refinamento comum. A referência é o ótimo do subproblema de oito bits, não do escalonamento global.
- Canais: distinguir ganho da distribuição bruta de sucesso já saturado no orçamento de 256. Viabilidade binária não implica prazos.
- Após refinamento, os controles também podem saturar qualidade; a amostra útil é uma propriedade do híbrido, sem contribuição exclusiva comprovada da QPU.
- FakeFez usa snapshot e compilação próprios; diferenças para hardware não isolam causalmente uma fonte de erro. Distâncias de distribuição incluem ruído de amostragem.
- Uma única rodada ampliada não permite medir reprodutibilidade entre rodadas ou dias; a segunda rodada prevista permanece necessária.
- Os novos dados físicos não corrigem a perda de representação global do offloading nem a inviabilidade de serviço já diagnosticada nos cenários grandes.

Arquivos: comparação por circuito, resumos, testes pareados, blocos, cobertura por instância, gráfico e audit.json. Dados brutos preservados em hardware/round1 e no diretório do piloto.